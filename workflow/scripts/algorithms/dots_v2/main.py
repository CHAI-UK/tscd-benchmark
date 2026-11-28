"""DOTS-v2: DOTS from the `dots-causal` PyPI package (version set in workflow/envs/dots_v2.yml).

Unlike `dots/main.py` (the frozen code used for the paper), this wrapper follows
the package API. Each config hyperparameter is passed, under its own name, to
either `DOTS(...)` or `DOTS.fit(...)`, whichever accepts it. Options added in
later package releases can therefore be used from a config without editing
this file. Unknown names fail early instead of being silently ignored.
"""
import inspect
import time

import pandas as pd
from dots_causal import DOTS, __version__ as dots_version

from graph_utils import save_result_adjmat

# Paper settings, used unless a config overrides them. The package's own
# default is residue=True, whereas the paper used residue=False.
DEFAULTS = {'masking': True, 'residue': False}

df = pd.read_csv(snakemake.input['data'])
df_lag = pd.read_csv(snakemake.input['data_lag'])

nb_vars = df.shape[1]
nb_nodes = df_lag.shape[1]
nb_lags = nb_nodes // nb_vars

opt = {**DEFAULTS, **dict(snakemake.params['alg_opt'])}

# Set by the wrapper from the data, not from the config.
fixed = {'self', 'n_nodes', 'X', 'nb_timesteps', 'nb_variables'}
init_names = set(inspect.signature(DOTS.__init__).parameters) - fixed
fit_names = set(inspect.signature(DOTS.fit).parameters) - fixed

unknown = sorted(set(opt) - init_names - fit_names)
if unknown:
    raise ValueError(
        f"DOTS-v2: hyperparameter(s) {unknown} are not accepted by dots-causal {dots_version}. "
        f"Constructor arguments: {sorted(init_names)}; fit arguments: {sorted(fit_names)}.")

init_kwargs = {k: v for k, v in opt.items() if k in init_names}
fit_kwargs = {k: v for k, v in opt.items() if k in fit_names and k not in init_names}

print(f"DOTS-v2 (dots-causal {dots_version}): init={init_kwargs} fit={fit_kwargs}")

model = DOTS(nb_nodes, **init_kwargs)

t_start = time.time()
adj = model.fit(df_lag.to_numpy(), nb_timesteps=nb_lags, nb_variables=nb_vars, **fit_kwargs)
t_delta = time.time() - t_start

# lagged adjmat
df_adj = pd.DataFrame(adj, columns=df_lag.columns, index=df_lag.columns)
save_result_adjmat(df_adj, df.columns, snakemake.output['pred'])

pd.DataFrame([t_delta], columns=['runtime']).to_csv(snakemake.output['info'], index=False)
