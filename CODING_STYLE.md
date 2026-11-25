## Preferences regarding code-style

- Add no comments or doc-strings in the code.
- Keep a functional programming style, avoiding side effects and mutable state.
- Use dataclasses for structured data.
- Export plots as pdf files. Do not have titles for the plots, but give them appropriate filenames. Also only have one figure per pdf file. I dont want f.ex. one exported figure that contains multiple different plots.
- Simple is better than complex. Complex is better than complicated. Complicated is better than convoluted.
- Use type hints for all functions and methods.
- Clearly separate the source code and the example code. Keep a separate folder "examples" for example code. Within this, create a subfolder for each example, but try to create common abstractions that can be reused across examples.
- Manage dependencies using uv. Use commands like uv add, uv sync, uv run etc. Do not use pip or conda directly.
- Only use ASCII characters in the code. No Unicode characters.
- Use Pathlib for file paths.
- Keep Markdown files minimal. Use them only for essential information, and avoid long explanations.
