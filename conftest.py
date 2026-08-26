# Root-level pytest conftest.
#
# This file exists solely to force an OpenMP-safe import order for the test
# suite. Do not delete this "unused" import — removing it reintroduces a
# process-level segfault.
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
# torch's copy is loaded first (e.g. because pytest collects a test module
# that imports torch before one that imports/fits xgboost), the process
# segfaults (exit 139) as soon as xgboost tries to run. If xgboost's OpenMP
# is loaded first instead, both runtimes coexist without crashing.
#
# Import order across test modules is determined by pytest collection order,
# which we don't want to depend on. Importing xgboost here, before any test
# module is collected, guarantees XGBoost's OpenMP runtime always wins the
# race, regardless of which test files import torch.
import xgboost  # noqa: F401  (import order side effect only; see comment above)
