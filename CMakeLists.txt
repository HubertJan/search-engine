cmake_minimum_required(VERSION 3.18)
project(search_engine_core LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

# libstemmer via ExternalProject
include(ExternalProject)
set(STEMMER_INSTALL_DIR ${CMAKE_BINARY_DIR}/_deps/libstemmer-install)
file(MAKE_DIRECTORY ${STEMMER_INSTALL_DIR}/include ${STEMMER_INSTALL_DIR}/lib)

ExternalProject_Add(libstemmer_ext
    GIT_REPOSITORY https://github.com/zvelo/libstemmer.git
    GIT_TAG        master
    GIT_SHALLOW    TRUE
    PREFIX         ${CMAKE_BINARY_DIR}/_deps/libstemmer
    CMAKE_ARGS
        -DCMAKE_INSTALL_PREFIX=${STEMMER_INSTALL_DIR}
        -DCMAKE_BUILD_TYPE=Release
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5
    BUILD_BYPRODUCTS ${STEMMER_INSTALL_DIR}/lib/libstemmer.a
    UPDATE_COMMAND ""
)

add_library(stemmer STATIC IMPORTED)
add_dependencies(stemmer libstemmer_ext)
set_target_properties(stemmer PROPERTIES
    IMPORTED_LOCATION ${STEMMER_INSTALL_DIR}/lib/libstemmer.a
)
target_include_directories(stemmer INTERFACE ${STEMMER_INSTALL_DIR}/include)

# Core static library (no pybind11); PIC required when linking into .so
add_library(search_engine_core_lib STATIC
    src/search_engine_core/common/bm25.cpp
    src/search_engine_core/tokenizer/tokenizer.cpp
    src/search_engine_core/snippeter/snippeter.cpp
    src/search_engine_core/inverted_index/inverted_index.cpp
    src/search_engine_core/inverted_index_builder/inverted_index_builder.cpp
    src/search_engine_core/text_features/text_features.cpp
)
set_target_properties(search_engine_core_lib PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(search_engine_core_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src/search_engine_core)
target_link_libraries(search_engine_core_lib PUBLIC stemmer)

# Pybind11 module
pybind11_add_module(search_engine_core MODULE WITH_SOABI
    src/search_engine_core/search_engine_core.cpp
    src/search_engine_core/tokenizer/py_tokenizer.cpp
    src/search_engine_core/snippeter/py_snippeter.cpp
    src/search_engine_core/inverted_index/py_inverted_index.cpp
    src/search_engine_core/inverted_index_builder/py_inverted_index_builder.cpp
    src/search_engine_core/text_features/py_text_features.cpp
)
target_link_libraries(search_engine_core PRIVATE search_engine_core_lib)
add_dependencies(search_engine_core libstemmer_ext)

# Install
if(DEFINED SKBUILD)
    install(TARGETS search_engine_core DESTINATION .)
    install(FILES src/search_engine_core/__init__.pyi
            DESTINATION search_engine_core)
else()
    install(TARGETS search_engine_core
            LIBRARY DESTINATION lib)
endif()

# C++ tests (only when not building a wheel)
if(NOT DEFINED SKBUILD)
    include(CTest)
    enable_testing()
    add_subdirectory(tests_cpp)
endif()

# Generate .clangd for IDE
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/clangd.in
    ${CMAKE_SOURCE_DIR}/.clangd
    @ONLY
)
