# Package-level OpenMP import-order guard.
#
# Do not delete this "unused" import — removing it reintroduces a
# process-level segfault with no obvious cause.
#
# Background: two different OpenMP runtimes can end up loaded in the same
# process on this project's macOS dev environment:
#   - torch's own bundled copy at
#     .venv/lib/python3.13/site-packages/torch/lib/libomp.dylib
#   - xgboost's `@rpath/libomp.dylib`, which resolves to the Homebrew
#     libomp (see the `brew install libomp` note above the xgboost pin in
#     requirements.txt)
#
# Loading both OpenMP runtimes in one process is undefined behaviour. If
# torch's copy is loaded first (e.g. because some code imports
# ctp.features.graphs or ctp.models.gnn, which pull in torch, and later
# fits an XGBoost model in the same process), the process segfaults
# (exit 139) as soon as xgboost tries to run its fit. If xgboost's OpenMP
# is loaded first instead, both runtimes coexist without crashing.
#
# Scope of this guard: it protects any process that imports something from
# `ctp` before torch's OpenMP runtime gets loaded. Importing xgboost at
# package import time guarantees XGBoost's OpenMP runtime wins the race for
# every such caller, notebooks and ad hoc scripts included.
#
# It does NOT cover a module that imports torch before it imports anything
# from `ctp` — by then torch's OpenMP is already loaded and this guard fires
# too late. That is exactly what happens during pytest collection: some test
# modules `import torch` first and `from ctp...` second. Root conftest.py is
# the second layer that covers that case, by importing xgboost before any
# test module is collected. The two guards are not redundant; each covers an
# import order the other doesn't.
#
# Cost: `import xgboost` takes ~1.2s, so every `ctp` import now pays that
# cost, including lightweight modules like `ctp.config`. That is a
# deliberate trade — the alternative is an unexplained segfault in a
# notebook or script with no traceback pointing at the real cause.
import xgboost  # noqa: F401  (import order side effect only; see comment above)
