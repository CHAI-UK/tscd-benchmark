# DOTS-v2

DOTS installed from PyPI as [`dots-causal`](https://pypi.org/project/dots-causal/) (source: [chai-uk/dots](https://github.com/chai-uk/dots)). It tracks the package as it evolves.

To replicate the paper, use the frozen implementation in the sibling [`dots/`](../dots) directory instead; the `paper_*` configs already do. With `dots-causal` 0.1.0 and the same PyTorch version, DOTS-v2 returns the same graphs as `dots/` for the paper's settings (checked on `dots/test_data`). The paper itself ran on PyTorch 1.12.1, while `dots-causal` needs PyTorch ≥ 2.0.

## Files

- `main.py` — Snakemake entry point (referenced from configs as `dots_v2/main.py`).

## Hyperparameters

Each config hyperparameter is passed, under its own name, to `DOTS(...)` or `DOTS.fit(...)`, whichever accepts it, so names follow the package API rather than the `dots/` wrapper. Options added in later package releases can be used from a config without changing `main.py`, and a name the installed version does not accept fails the job with the list of valid names. `n_nodes`, `nb_timesteps` and `nb_variables` are set from the data.

For `dots-causal` 0.1.0:

| `dots/` (paper) | DOTS-v2 | Passed to |
|---|---|---|
| `lr` | `learning_rate` | `DOTS(...)` |
| `batch_size` | `batch_size` | `DOTS(...)` |
| `nn_depth` | `nn_depth_mul` | `DOTS(...)` |
| `steps` | `steps` | `DOTS(...)` |
| `early_stop` | `esw` | `DOTS(...)` |
| — | `masking`, `residue`, `epochs` | `DOTS(...)` |
| `n_ord` | `nb_orderings` | `fit(...)` |
| `constraint` | `constraint` | `fit(...)` |
| `const_inst` | `inst_const` | `fit(...)` |
| `norm`, `theta` | not available in 0.1.0 (always normalised, `theta = 0`) | — |

`masking` and `residue` default to the paper settings (`True` and `False`). Note that the package's own default for `residue` is `True`.

See `config/config_dots_v2.yml` for an example that runs both versions side by side.

## Environment

`workflow/envs/dots_v2.yml`: Python, R with `mgcv` (CAM pruning), and `dots-causal` from PyPI. The package version is pinned there. To move DOTS-v2 to a new release, bump the pin. Snakemake builds a new env whenever the file changes, and you can rerun `config/config_dots_v2.yml` to compare the release with the paper version.
