from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup


def _default_lib_dirs() -> list[str]:
    candidates = [
        Path("/opt/homebrew/lib"),
        Path("/usr/local/lib"),
        Path("/usr/lib"),
    ]
    return [str(p) for p in candidates if p.exists()]


def _default_include_dirs() -> list[str]:
    candidates = [
        Path("/opt/homebrew/include"),
        Path("/usr/local/include"),
    ]
    return [str(p) for p in candidates if p.exists()]


ext_modules = [
    Pybind11Extension(
        "persistent_search_engine.se_tokenizer",
        ["src/persistent_search_engine/py_tokenizer.cpp"],
        libraries=["stemmer"],
        library_dirs=_default_lib_dirs(),
        include_dirs=_default_include_dirs(),
    )
]

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)
