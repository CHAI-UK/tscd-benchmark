# DOTS-v2

DOTS installed from PyPI as [`dots-causal`](https://pypi.org/project/dots-causal/) (source: [chai-uk/dots](https://github.com/chai-uk/dots)). It tracks the package as it evolves; the version is pinned in `workflow/envs/dots_v2.yml` (currently **0.3.0**).

To replicate the paper, use the frozen implementation in the sibling [`dots/`](../dots) directory instead; the `paper_*` configs already do. In a prior check on `dots/test_data`, DOTS-v2 (`dots-causal` 0.2.0) returned the same graphs as `dots/` with a fixed seed, the same PyTorch version and matching settings (including `voting_threshold`, `normalize` and `allow_instantaneous`). The paper itself ran on PyTorch 1.12.1, while `dots-causal` needs PyTorch ≥ 2.0.

## Files

- `main.py` — Snakemake entry point (referenced from configs as `dots_v2/main.py`).

## How the wrapper calls the package

`main.py` targets the `dots-causal` ≥ 0.2.0 interface: `DOTS(*, max_lag, ...)` and `fit(raw_time_series)`, which lags the data itself and returns the lagged adjacency matrix.

- **Lag:** `max_lag` is set from the dataset (the benchmark's `samples_lagged.csv`), like for every other method, so it cannot be set in the config. Before fitting, the wrapper checks that the package's lagging (`dots_causal.make_lagged`) reproduces `samples_lagged.csv` exactly, so DOTS-v2 sees the same input as the other methods.
- **Hyperparameters:** every config hyperparameter is passed to `DOTS(...)` under its own name, so names follow the package API rather than the `dots/` wrapper. Options added in later package releases can be used from a config without changing `main.py`. A name the installed version does not accept fails the job with the list of valid names.
- **Defaults:** `masking` and `residue` default to the paper settings (`True` and `False`). The package's own default for `residue` is `True`.

## Hyperparameters (dots-causal 0.3.0)

| `dots/` (paper) | DOTS-v2 | Notes |
|---|---|---|
| `lr` | `learning_rate` | |
| `batch_size` | `batch_size` | |
| `nn_depth` | `nn_depth_mul` | |
| `steps` | `steps` | |
| `early_stop` | `esw` | |
| `n_ord` | `n_orderings` | |
| `theta` | `voting_threshold` | |
| `norm` | `normalize` | |
| `const_inst` | `allow_instantaneous` | Inverted: `const_inst: True` ↔ `allow_instantaneous: False`. |
| `constraint` | — | The temporal constraint is always applied, so the `DOTS-noconst` variant has no DOTS-v2 equivalent. |
| — | `pruning_cutoff` | p-value threshold of CAM pruning (fixed at 0.001 in the paper code). |
| — | `random_state` | Seeds PyTorch, NumPy and `random` at the start of `fit`. |
| — | `masking`, `residue`, `epochs` | |

See `config/config_dots_v2.yml` for an example that runs both versions side by side.

## Environment

`workflow/envs/dots_v2.yml`: Python and `dots-causal` from PyPI. CAM pruning in 0.3.0 uses Python and SciPy. To move DOTS-v2 to a new release, bump the pin there (and update `main.py` if the release changes the interface). Snakemake builds a new env whenever the file changes, and you can rerun `config/config_dots_v2.yml` to compare the release with the paper version.
