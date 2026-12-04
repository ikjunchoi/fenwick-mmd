"""Build real/complex serial Fenwick sweeps with transposed reverse paths."""

from pathlib import Path

import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup


ROOT = Path(__file__).resolve().parent
extensions = [
    Extension(
        f"methods.fenwick.{name}",
        [str(ROOT / f"{name}.pyx")],
        include_dirs=[numpy.get_include()],
        language="c++" if name == "topology" else "c",
        extra_compile_args=["-O3", "-std=c++11"] if name == "topology" else ["-O3"],
    )
    for name in ("topology", "core")
]

setup(
    name="fenwickmmd-fenwick",
    packages=["methods.fenwick"],
    package_dir={"methods.fenwick": str(ROOT)},
    ext_modules=cythonize(
        extensions, language_level=3,
        build_dir=str(ROOT / "_build" / "cython"),
    ),
)
