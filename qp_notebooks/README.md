# qp_notebooks

Exploration space using [marimo](https://marimo.io) notebooks; not used by the app or CI.

| Path | Contents |
|---|---|
| `src/test.py` | marimo notebook (the working copy) |
| `src/__marimo__/test.ipynb`, `session/` | exported notebook and marimo session cache |
| `src/qp_notebooks/` | empty package stub required by the workspace |

```bash
uv run marimo edit qp_notebooks/src/test.py     # edit
uv run marimo run  qp_notebooks/src/test.py     # run as an app
```

Ruff is configured to skip this folder (`ruff.toml`).
