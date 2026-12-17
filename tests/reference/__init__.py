"""Reference implementations (oracles) for the tests: the mdx2 <= 1.0.5 code paths that mdx2 2.0's compiled engines
must reproduce. Formerly available as --engine reference (removed in 2.0). Each run_* takes the command's
Parameters and writes the same output file as the command."""

import importlib
import sys

# joblib's worker processes cannot import the tests package (only mdx2 is installed): send the oracles' functions by
# value, not by reference (this covers the package's submodules too). joblib from pip bundles cloudpickle; conda-forge's
# uses the standalone package
for _name in ("joblib.externals.cloudpickle", "cloudpickle"):
    try:
        importlib.import_module(_name).register_pickle_by_value(sys.modules[__name__])
    except ImportError:
        pass
