"""Build only the local CTT extensions, independently of other backends."""

from pathlib import Path
import sys

import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent.parent
NATIVE_MODULES = ("ktc", "gaussianc", "laplacec", "compressc", "cttc")
extensions = [
    Extension(
        f"methods.ctt.{name}",
        [str(ROOT / f"{name}.pyx")],
        include_dirs=[numpy.get_include()],
        extra_compile_args=["-O3"],
        libraries=[] if sys.platform == "win32" else ["m"],
    )
    for name in NATIVE_MODULES
]

setup(
    name="fenwickmmd-ctt",
    packages=["methods.ctt"],
    package_dir={"methods.ctt": str(ROOT)},
    ext_modules=cythonize(
        extensions,
        language_level=3,
        include_path=[str(PROJECT_ROOT)],
        build_dir=str(ROOT / "_build" / "cython"),
    ),
)
