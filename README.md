# Search Engine

## Setup

To be able to use `nlp`, our tokenizer library, you have to first run:

`python -m spacy download en_core_web_sm`

## Build and install

Install the package (including the `search_engine_core` C++ extension):

```bash
pip install .
```

For an editable install during development:

```bash
pip install -e .
```

The build uses **scikit-build-core** and **CMake**. The **libstemmer** dependency (Snowball stemming) is fetched and built automatically from [zvelo/libstemmer](https://github.com/zvelo/libstemmer) via CMake’s `ExternalProject_Add`; you do not need to install libstemmer manually. The first build requires network access to clone the repository.

For environments without network access, you can still install libstemmer to a prefix and point the build at it, or use the optional script:

```bash
# From the libstemmer_c source directory after building with make:
/path/to/search-engine/scripts/install_libstemmer.sh "$HOME/.local"
```

## C++ tests

To build and run the pure C++ tests (no Python):

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
```

Test executables are also available under `build/tests_cpp/`.
