"""Build the block backend independently of other methods."""

from pathlib import Path

import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup


ROOT = Path(__file__).resolve().parent
extension = Extension(
    "methods.block.core",
    [str(ROOT / "core.pyx")],
    include_dirs=[numpy.get_include()],
    extra_compile_args=["-O3"],
)

setup(
    name="fenwickmmd-block",
    packages=["methods.block"],
    package_dir={"methods.block": str(ROOT)},
    ext_modules=cythonize(
        [extension], language_level=3,
        build_dir=str(ROOT / "_build" / "cython"),
    ),
)
