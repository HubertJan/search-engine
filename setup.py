import sys
from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

BASE_DIR = Path(__file__).parent
SRC_DIR = BASE_DIR / "src"
PKG_DIR = SRC_DIR / "search_engine_core"


def default_lib_dirs() -> list[str]:
    candidates = [
        Path("/opt/homebrew/lib"),
        Path("/usr/local/lib"),
        Path("/usr/lib"),
        Path("/sc/home/julian.berg/tmp/snowball/libstemmer_c-3.0.0"),
    ]
    return [str(p) for p in candidates if p.exists()]


def default_include_dirs() -> list[str]:
    candidates = [
        Path("/opt/homebrew/include"),
        Path("/usr/local/include"),
        Path("/sc/home/julian.berg/tmp/snowball/libstemmer_c-3.0.0/include"),
    ]
    return [str(p) for p in candidates if p.exists()]


def get_compile_args() -> list[str]:
    args = ["-std=c++20", "-O3"]
    if sys.platform == "darwin":
        args.append("-mmacosx-version-min=10.15")
    return args


ext_modules = [
    Pybind11Extension(
        "search_engine_core",
        [
            "src/search_engine_core/common/bm25.cpp",
            "src/search_engine_core/search_engine_core.cpp",
            "src/search_engine_core/tokenizer/tokenizer.cpp",
            "src/search_engine_core/tokenizer/py_tokenizer.cpp",
            "src/search_engine_core/snippeter/snippeter.cpp",
            "src/search_engine_core/snippeter/py_snippeter.cpp",
            "src/search_engine_core/inverted_index/inverted_index.cpp",
            "src/search_engine_core/inverted_index/py_inverted_index.cpp",
            "src/search_engine_core/inverted_index_builder/inverted_index_builder.cpp",
            "src/search_engine_core/inverted_index_builder/py_inverted_index_builder.cpp",
            "src/search_engine_core/text_features/text_features.cpp",
            "src/search_engine_core/text_features/py_text_features.cpp",
        ],
        include_dirs=["src/search_engine_core", *default_include_dirs()],
        libraries=["stemmer"],
        library_dirs=default_lib_dirs(),
        extra_compile_args=get_compile_args(),
    ),
]


setup(
    name="search_engine_core",
    version="0.1.0",
    description="C++ core bindings for search engine",
    package_dir={"": "src"},
    packages=["search_engine_core"],
    package_data={
        "search_engine_core": ["*.pyi", "py.typed"],
    },
    include_package_data=True,
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
)
