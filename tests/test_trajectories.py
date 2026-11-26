import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.linalg import expm

from buoyestimation.model import (
    Dynamics,
    Sponge,
    StochasticSponge,
    band_modes,
    build_dynamics,
    build_track,
    captured_fraction,
    current_field,
    encounter_frequency,
    fourier_current,
    gauss_legendre,
    gauss_legendre_error,
    increments,
    joint_step,
    known_current,
    node_count,
    resolved_drift,
    sponge_profile,
    step_moments,
    stochastic_sponge,
    stokes_drift,
    stokes_velocity,
    transition,
    velocity_rows,
    vertical_stokes_velocity,
    wave_operator,
    wave_step_moments,
)
from buoyestimation.prior import Band, WaveSpectrum, intrinsic_frequency
from buoyestimation.wacuba import Grid, flat_dtn

SPECTRUM = WaveSpectrum(hs=1.5, tp=8.0, theta0=0.0, spread=10.0, depth=30.0)
GRID = Grid(500.0, 500.0, 80, 80)
BAND = Band(0.6, 2.5, np.deg2rad(75.0))
SPONGE = Sponge(width=100.0, attenuation=5.0)
DT = 1.0


def relative(a: jnp.ndarray, b: jnp.ndarray) -> float:
    return float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(b)))


@pytest.fixture(scope="module")
def modes():
    return band_modes(GRID, SPECTRUM, BAND)


@pytest.fixture(scope="module")
def fourier(modes):
    current = fourier_current(GRID, 1, 0.5, 0.2, 100.0)
    sponge = stochastic_sponge(modes, sponge_profile(GRID, SPONGE, SPECTRUM))
    dynamics = build_dynamics(modes, current, sponge, SPECTRUM.depth, DT)
    return current, dynamics, 0.3 * current.scale


@pytest.fixture(scope="module")
def positions():
    start = jax.random.uniform(jax.random.key(0), (12, 2), minval=60, maxval=440)
    t = DT * jnp.arange(41)[:, None, None]
    wobble = 0.3 * jnp.sin(0.8 * t + jnp.arange(12)[None, :, None])
    return start + t * jnp.array([0.2, 0.05]) + wobble


def test_step_moments_are_the_continuous_covariances():
    dim, dt = 4, 0.7
    a = jax.random.normal(jax.random.key(1), (dim, dim))
    drift = a - a.T - 0.3 * jnp.eye(dim)
    b = jax.random.normal(jax.random.key(2), (dim, dim))
    diffusion = b @ b.T
    quadrature = gauss_legendre(3, dt)
    moments = step_moments(drift, diffusion, quadrature)

    def integrate(slope, value, duration):
        h = duration / 500

        def advance(v, _):
            k1 = slope(v)
            k2 = slope(v + 0.5 * h * k1)
            k3 = slope(v + 0.5 * h * k2)
            k4 = slope(v + h * k3)
            return v + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6, None

        return jax.lax.scan(advance, value, None, length=500)[0]

    def lyapunov(p):
        return drift @ p + p @ drift.T + diffusion

    def noise_at(t):
        return integrate(lyapunov, jnp.zeros((dim, dim)), t)

    def later_with_earlier(later, earlier):
        return integrate(lambda c: drift @ c, noise_at(earlier), later - earlier)

    nodes = [float(s) for s in quadrature.nodes]
    assert jnp.allclose(moments.noise, noise_at(dt), atol=1e-10)
    for j, s in enumerate(nodes):
        assert jnp.allclose(moments.propagators[j], expm(s * drift), atol=1e-12)
        with_end = later_with_earlier(dt, s).T
        assert jnp.allclose(moments.with_end[j], with_end, atol=1e-10)
        for i, r in enumerate(nodes[j:], start=j):
            between = later_with_earlier(r, s)
            assert jnp.allclose(moments.between[i, j], between, atol=1e-10)
            assert jnp.allclose(moments.between[j, i], between.T, atol=1e-10)


def test_step_moments_reproduce_the_wave_transition(fourier, modes, positions):
    current, dynamics, beta = fourier
    track = build_track(modes, current, positions, gauss_legendre(2, DT), jnp.zeros(2))
    moments = wave_step_moments(track, dynamics, beta)
    step, noise = transition(dynamics, beta)
    assert jnp.allclose(moments.step, step, atol=1e-12)
    assert jnp.allclose(moments.noise, noise, atol=1e-12)


def test_captured_fraction_tends_to_the_exact_chord_integral():
    sigma = jnp.linspace(0.05, 3.0, 30)
    exact = jnp.sinc(sigma * DT / (2 * jnp.pi)) ** 2
    errors = [
        float(jnp.max(jnp.abs(captured_fraction(sigma, gauss_legendre(n, DT)) - exact)))
        for n in (1, 2, 3, 4)
    ]
    assert errors[-1] < 1e-4
    assert all(later < earlier for earlier, later in zip(errors, errors[1:]))


def test_quadrature_converges_within_its_bound(fourier, modes, positions):
    current, dynamics, beta = fourier
    frequency = encounter_frequency(modes, positions, DT)

    def at(n_nodes: int):
        quadrature = gauss_legendre(n_nodes, DT)
        drift = stokes_drift(modes, BAND, SPECTRUM, quadrature)
        track = build_track(modes, current, positions, quadrature, drift)
        return increments(track, wave_step_moments(track, dynamics, beta), beta)

    reference = at(8)
    noise_errors = []
    for n_nodes in (2, 3, 4):
        approximate = at(n_nodes)
        bound = gauss_legendre_error(n_nodes, frequency * DT)
        assert relative(approximate.wave, reference.wave) < bound
        assert relative(approximate.offset, reference.offset) < bound
        noise_errors.append(relative(approximate.noise, reference.noise))
        assert relative(approximate.cross, reference.cross) < 0.15
    assert noise_errors[0] < 0.15
    assert noise_errors[0] > noise_errors[1] > noise_errors[2]
    n_nodes = node_count(frequency, DT, 1e-5)
    assert gauss_legendre_error(n_nodes, frequency * DT) < 1e-5


def test_joint_step_is_a_covariance(fourier, modes, positions):
    current, dynamics, beta = fourier
    track = build_track(modes, current, positions, gauss_legendre(2, DT), jnp.zeros(2))
    moments = wave_step_moments(track, dynamics, beta)
    _, covariance, _ = joint_step(moments, increments(track, moments, beta), 3)
    assert jnp.max(jnp.abs(covariance - covariance.T)) < 1e-14
    assert jnp.linalg.eigvalsh(covariance)[0] > -1e-10


def test_current_offset_is_affine_in_beta(fourier, modes, positions):
    current, dynamics, beta = fourier
    quadrature = gauss_legendre(3, DT)
    track = build_track(modes, current, positions, quadrature, jnp.zeros(2))
    direct = build_track(
        modes,
        known_current(*current_field(current, beta)),
        positions,
        quadrature,
        jnp.zeros(2),
    )
    moments = wave_step_moments(track, dynamics, beta)
    assert jnp.allclose(
        increments(track, moments, beta).offset,
        increments(direct, moments, jnp.zeros(0)).offset,
        atol=1e-12,
    )


def test_drift_correction_matches_exact_drifters(modes):
    zeros = jnp.zeros((GRID.ny, GRID.nx))
    free = wave_operator(
        modes, SPECTRUM.depth, flat_dtn(GRID, SPECTRUM.depth), zeros, zeros
    )
    dynamics = Dynamics(
        free,
        jnp.zeros((0, modes.dim, modes.dim)),
        StochasticSponge(jnp.zeros_like(free)),
        DT,
    )
    n_steps, n_buoys, n_sub = 200, 20, 10
    h = DT / n_sub
    half, full = expm(0.5 * h * free), expm(h * free)

    def velocity(x, points):
        ux, uy = velocity_rows(modes, points)
        return jnp.stack([ux @ x, uy @ x], axis=-1)

    def rk4(state, _):
        x, points = state
        middle, end = half @ x, full @ x
        k1 = velocity(x, points)
        k2 = velocity(middle, points + 0.5 * h * k1)
        k3 = velocity(middle, points + 0.5 * h * k2)
        k4 = velocity(end, points + h * k3)
        return (end, points + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6), None

    def record(state, _):
        state, _ = jax.lax.scan(rk4, state, None, length=n_sub)
        return state, state

    @jax.jit
    def simulate(key):
        wave_key, buoy_key = jax.random.split(key)
        x = jax.random.normal(wave_key, (modes.dim,))
        points = jax.random.uniform(buoy_key, (n_buoys, 2), maxval=GRID.lx)
        _, (xs, tracks) = jax.lax.scan(record, (x, points), None, length=n_steps)
        return (
            jnp.concatenate([x[None], xs]),
            jnp.concatenate([points[None], tracks]),
        )

    quadrature = gauss_legendre(2, DT)
    expected = resolved_drift(modes, quadrature)
    times = DT * jnp.arange(1, n_steps + 1)
    centred = (times - times.mean()) / jnp.sum((times - times.mean()) ** 2)

    def drift_error(drift):
        errors = []
        for seed in range(4):
            xs, tracks = simulate(jax.random.key(seed))
            track = build_track(
                modes, known_current(zeros, zeros), tracks, quadrature, drift
            )
            moments = wave_step_moments(track, dynamics, jnp.zeros(0))
            step = increments(track, moments, jnp.zeros(0))
            predicted = jnp.einsum("kpd,kd->kp", step.wave, xs[:-1]) + step.offset
            residual = track.positions[1:] - track.positions[0]
            residual = residual - jnp.cumsum(predicted, axis=0)
            errors.append(jnp.mean(centred @ residual[:, :n_buoys]))
        return float(jnp.mean(jnp.stack(errors)))

    uncorrected = drift_error(jnp.zeros(2))
    corrected = drift_error(expected)
    assert uncorrected == pytest.approx(float(expected[0]), rel=0.2)
    assert abs(corrected) < 0.15 * float(expected[0])


def test_surface_stokes_drift_is_the_classical_formula():
    k = jnp.linspace(0.01, 0.5, 50)
    kx, ky = k * 0.8, k * 0.6
    sigma = intrinsic_frequency(k, SPECTRUM.depth)
    variance = jnp.full_like(k, 0.5)
    total = stokes_velocity(kx, ky, variance, sigma) + vertical_stokes_velocity(
        kx, ky, variance, sigma
    )
    kh = k * SPECTRUM.depth
    classical = sigma * k * 2 * variance * jnp.cosh(2 * kh) / (2 * jnp.sinh(kh) ** 2)
    assert jnp.allclose(jnp.hypot(total[:, 0], total[:, 1]), classical, rtol=1e-10)
