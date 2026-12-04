from pathlib import Path

import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup


ROOT = Path(__file__).resolve().parent

extension = Extension(
    "methods.fake_fenwick.core",
    [str(ROOT / "core.pyx")],
    include_dirs=[numpy.get_include()],
    extra_compile_args=[
        "-O3",
        "-march=native",
        "-funroll-loops",
    ],
    extra_link_args=["-lm"],
    language="c",
)

setup(
    name="fake_fenwick",
    ext_modules=cythonize([extension], language_level="3"),
)
