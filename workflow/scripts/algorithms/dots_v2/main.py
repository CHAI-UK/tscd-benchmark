"""DOTS-v2: DOTS from the `dots-causal` PyPI package (version set in workflow/envs/dots_v2.yml).

Unlike `dots/main.py` (the frozen code used for the paper), this wrapper follows
the package API. Each config hyperparameter is passed, under its own name, to
`DOTS(...)`. Options added in later package releases can therefore be used
from a config without editing this file. Unknown names fail early instead of
being silently ignored.

Written for the dots-causal >= 0.2.0 interface: `DOTS(*, max_lag, ...)` and
`fit(raw_time_series)`, which does the lagging itself and returns the lagged
adjacency matrix as a DataFrame.
"""
import inspect
import time

import numpy as np
import pandas as pd
from dots_causal import DOTS, make_lagged, __version__ as dots_version

from graph_utils import save_result_adjmat

# Paper settings, used unless a config overrides them. The package's own
# default is residue=True, whereas the paper used residue=False.
DEFAULTS = {'masking': True, 'residue': False}

df = pd.read_csv(snakemake.input['data'])
df_lag = pd.read_csv(snakemake.input['data_lag'])

# The lag is set by the dataset (as for every other method), not by the config.
max_lag = df_lag.shape[1] // df.shape[1] - 1

# Paramspace yields NumPy scalars; the package expects plain Python values
# (e.g. `random.seed` rejects np.int64).
opt = {k: (v.item() if isinstance(v, np.generic) else v)
       for k, v in {**DEFAULTS, **dict(snakemake.params['alg_opt'])}.items()}

accepted = set(inspect.signature(DOTS.__init__).parameters) - {'self', 'max_lag'}
unknown = sorted(set(opt) - accepted)
if unknown:
    raise ValueError(
        f"DOTS-v2: hyperparameter(s) {unknown} are not accepted by dots-causal {dots_version}. "
        f"Accepted: {sorted(accepted)}. (max_lag is set from the data.)")

# DOTS lags the raw series itself. Make sure it sees exactly the lagged data
# the benchmark prepared, so DOTS-v2 is evaluated on the same input as the other methods.
lagged = make_lagged(df, max_lag)
if list(lagged.columns) != list(df_lag.columns) or not np.allclose(lagged.to_numpy(), df_lag.to_numpy()):
    raise ValueError("DOTS-v2: dots_causal.make_lagged does not reproduce the benchmark's samples_lagged.csv")

print(f"DOTS-v2 (dots-causal {dots_version}): max_lag={max_lag} {opt}")

model = DOTS(max_lag=max_lag, **opt)

t_start = time.time()
df_adj = model.fit(df)  # lagged adjacency matrix (DataFrame), columns <name>_lag<k>
t_delta = time.time() - t_start

save_result_adjmat(df_adj, df.columns, snakemake.output['pred'])

pd.DataFrame([t_delta], columns=['runtime']).to_csv(snakemake.output['info'], index=False)
