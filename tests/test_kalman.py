import jax
import jax.numpy as jnp
import pytest
from jax.scipy.stats import multivariate_normal

from buoybayesianinference.inference import (
    Gaussian,
    LinearGaussian,
    Measurement,
    StateSpace,
    fisher_information,
    innovations,
    log_likelihood,
    rts_smoother,
    sample,
)

DIM, N_STEPS, SEGMENT = 3, 7, 3


def random_cov(key: jax.Array, size: int) -> jax.Array:
    a = jax.random.normal(key, (size, size))
    return a @ a.T / size + 0.1 * jnp.eye(size)


def toy_space(
    theta: jax.Array,
    first_value: jax.Array | None = None,
    values: jax.Array | None = None,
) -> StateSpace:
    keys = iter(jax.random.split(jax.random.key(0), 16))
    matrices = 0.6 * jax.random.normal(next(keys), (N_STEPS, DIM, DIM))
    matrices = matrices + theta[0] * jnp.eye(DIM)
    offsets = theta[1] * jax.random.normal(next(keys), (N_STEPS, DIM))
    noise = random_cov(next(keys), DIM)
    rows = jax.random.normal(next(keys), (N_STEPS, 2, DIM))
    default = jax.random.normal(next(keys), (N_STEPS, 2))
    values = default if values is None else values
    first_value = jnp.array([1.0]) if first_value is None else first_value
    observation_noise = random_cov(next(keys), 2)
    prior = Gaussian(jax.random.normal(next(keys), (DIM,)), random_cov(next(keys), DIM))
    first = Measurement(
        LinearGaussian(jnp.ones((1, DIM)), jnp.array([0.3]), jnp.array([[0.5]])),
        first_value,
    )

    def step(k: jax.Array) -> tuple[LinearGaussian, Measurement]:
        observed = LinearGaussian(rows[k], jnp.zeros(2), observation_noise)
        return LinearGaussian(matrices[k], offsets[k], noise), Measurement(
            observed, values[k]
        )

    return StateSpace(prior, first, step, N_STEPS)


def dense(space: StateSpace) -> tuple[Gaussian, Gaussian, jax.Array]:
    means = [space.prior.mean]
    transitions = [space.step(k)[0] for k in range(N_STEPS)]
    for t in transitions:
        means.append(t.matrix @ means[-1] + t.offset)
    size = (N_STEPS + 1) * DIM
    cov = jnp.zeros((size, size)).at[:DIM, :DIM].set(space.prior.cov)
    for k, t in enumerate(transitions):
        past = slice(0, (k + 1) * DIM)
        now, new = slice(k * DIM, (k + 1) * DIM), slice((k + 1) * DIM, (k + 2) * DIM)
        cross = t.matrix @ cov[now, past]
        cov = cov.at[new, past].set(cross).at[past, new].set(cross.T)
        cov = cov.at[new, new].set(t.matrix @ cov[now, now] @ t.matrix.T + t.noise)
    states = Gaussian(jnp.concatenate(means), cov)
    measurements = [space.first] + [space.step(k)[1] for k in range(N_STEPS)]
    blocks = [jnp.zeros((m.value.size, size)) for m in measurements]
    rows = jnp.concatenate(
        [
            b.at[:, k * DIM : (k + 1) * DIM].set(m.model.matrix)
            for k, (b, m) in enumerate(zip(blocks, measurements))
        ]
    )
    offset = jnp.concatenate([m.model.offset for m in measurements])
    noise = jax.scipy.linalg.block_diag(*[m.model.noise for m in measurements])
    observed = Gaussian(rows @ states.mean + offset, rows @ cov @ rows.T + noise)
    values = jnp.concatenate([m.value for m in measurements])
    gain = jnp.linalg.solve(observed.cov, rows @ cov).T
    posterior = Gaussian(
        states.mean + gain @ (values - observed.mean), cov - gain @ rows @ cov
    )
    return observed, posterior, values


def test_filter_and_smoother_match_the_dense_gaussian():
    space = toy_space(jnp.array([0.2, 1.0]))
    observed, posterior, values = dense(space)
    exact = multivariate_normal.logpdf(values, observed.mean, observed.cov)
    assert float(log_likelihood(space, SEGMENT)) == pytest.approx(
        float(exact), rel=1e-10
    )
    summaries, value = rts_smoother(
        space, lambda s, k: (s.mean, jnp.diagonal(s.cov)), SEGMENT
    )
    assert float(value) == pytest.approx(float(exact), rel=1e-10)
    assert jnp.allclose(summaries[0].ravel(), posterior.mean, atol=1e-10)
    assert jnp.allclose(summaries[1].ravel(), jnp.diagonal(posterior.cov), atol=1e-10)


def test_innovation_fisher_information_is_the_dense_one_on_average():
    theta = jnp.array([0.2, 1.0])

    def moments(t: jax.Array) -> tuple[jax.Array, jax.Array]:
        observed, _, _ = dense(toy_space(t))
        return observed.mean, observed.cov

    _, cov = moments(theta)
    d_mean, d_cov = jax.jacfwd(moments)(theta)
    precision = jnp.linalg.inv(cov)
    relative = jnp.einsum("ij,jkr->rik", precision, d_cov)
    exact = d_mean.T @ precision @ d_mean + 0.5 * jnp.einsum(
        "rij,sji->rs", relative, relative
    )

    @jax.vmap
    def information(key: jax.Array) -> jax.Array:
        _, first, values = sample(toy_space(theta), key)
        return fisher_information(lambda t: toy_space(t, first, values), theta)

    average = jnp.mean(information(jax.random.split(jax.random.key(1), 4000)), axis=0)
    assert jnp.allclose(average, exact, rtol=0.05, atol=0.05 * jnp.max(exact))
    first, rest = innovations(toy_space(theta))
    assert rest.residual.shape == (N_STEPS, 2) and first.residual.shape == (1,)
