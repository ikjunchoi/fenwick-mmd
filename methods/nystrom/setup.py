"""Build the Nyström feature and serial permutation backend."""
from pathlib import Path

from Cython.Build import cythonize
from setuptools import Extension, setup

ROOT = Path(__file__).resolve().parents[2]

setup(
    name="fenwickmmd-nystrom",
    ext_modules=cythonize(
        [Extension("methods.nystrom.core",
                   [str(ROOT / "methods/nystrom/core.pyx")],
                   extra_compile_args=["-O3"])],
        language_level=3,
    ),
)
