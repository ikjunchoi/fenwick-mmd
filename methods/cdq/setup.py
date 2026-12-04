from pathlib import Path

import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup


ROOT = Path(__file__).resolve().parent

extensions = [
    Extension(
        "methods.cdq.core",
        [str(ROOT / "core.pyx")],
        include_dirs=[numpy.get_include()],
        extra_compile_args=["-O3", "-march=native", "-funroll-loops"],
        language="c",
    ),
]

setup(
    name="cdq",
    ext_modules=cythonize(extensions, language_level="3"),
)
