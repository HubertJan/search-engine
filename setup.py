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
        "inverted_index.se_tokenizer",
        ["src/inverted_index/py_tokenizer.cpp"],
        libraries=["stemmer"],
        library_dirs=_default_lib_dirs(),
        include_dirs=_default_include_dirs(),
    ),
    Pybind11Extension(
        "inverted_index.se_inverted_index",
        ["src/inverted_index/py_inverted_index.cpp"],
        libraries=["stemmer"],
        library_dirs=_default_lib_dirs(),
        include_dirs=_default_include_dirs(),
        extra_compile_args=["-std=c++20", "-mmacosx-version-min=10.15"],
        extra_link_args=["-mmacosx-version-min=10.15"],
    ),
    Pybind11Extension(
        "inverted_index.se_index_builder",
        ["src/inverted_index/py_index_builder.cpp"],
        libraries=["stemmer"],
        library_dirs=_default_lib_dirs(),
        include_dirs=_default_include_dirs(),
        extra_compile_args=["-std=c++20", "-mmacosx-version-min=10.15"],
        extra_link_args=["-mmacosx-version-min=10.15"],
    ),
]

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)
