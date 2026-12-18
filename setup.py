"""Builds the optional C++ radon-transform extension (only needed for re-running the
linear-fit classification). Package metadata lives in pyproject.toml.

If no C++ compiler is available the build of the extension is skipped and everything
else (including reproducing all figures) still works.
"""
import sys

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

compile_args = ["/std:c++17", "/O2"] if sys.platform.startswith("win") else ["-std=c++17", "-O3"]

setup(
    ext_modules=[
        Pybind11Extension(
            "fklab.radon.radonc",
            sources=["fklab/radon/src/pybind_radon.cpp", "fklab/radon/src/radon.cpp"],
            extra_compile_args=compile_args,
            optional=True,
        )
    ],
)
