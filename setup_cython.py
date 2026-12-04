from pathlib import Path

import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup


ROOT = Path(__file__).resolve().parent


def method_extension(name):
    compile_args = ["-O3"] if name == "nystrom" else [
        "-O3", "-march=native", "-funroll-loops"
    ]
    return Extension(
        f"methods.{name}.core",
        [str(ROOT / "methods" / name / "core.pyx")],
        include_dirs=[numpy.get_include()],
        extra_compile_args=compile_args,
        language="c",
    )


extensions = [
    method_extension(name)
    for name in (
        "full",
        "fake_fenwick",
        "rff",
        "nystrom",
        "cdq",
        "block",
        "linear",
        "incomplete_ustat",
    )
]

setup(
    name="fenwickmmd-cython-methods",
    ext_modules=cythonize(extensions, language_level="3"),
)
