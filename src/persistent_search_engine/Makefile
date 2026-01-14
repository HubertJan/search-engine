CXX := g++
CXXFLAGS := -std=c++20 -fPIC
LDFLAGS := -lstemmer

SRC_DIR := src/persistent_search_engine
SRC := $(SRC_DIR)/build_inverted_index.cpp
TARGET := $(SRC_DIR)/build_inverted_index

PYTHON_INCLUDE := -I$(HOME)/.local/share/uv/python/cpython-3.13.9-linux-x86_64-gnu/include/python3.13
VENV_SITE_PACKAGES := .venv/lib/python3.13/site-packages

PYBIND11_INCLUDE := -I$(VENV_SITE_PACKAGES)/pybind11/include
PY_BIND_SRC := $(SRC_DIR)/py_tokenizer.cpp $(SRC_DIR)/tokenizer.cpp
PY_BIND_TARGET := $(SRC_DIR)/se_tokenizer.so

all: $(TARGET) $(PY_BIND_TARGET)

# Main executable
$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

# Python bindings
$(PY_BIND_TARGET): $(PY_BIND_SRC)
	$(CXX) $(CXXFLAGS) -shared $(PY_BIND_SRC) -o $@ $(LDFLAGS) $(PYTHON_INCLUDE) $(PYBIND11_INCLUDE)
	mv $@ $(VENV_SITE_PACKAGES)/

clean:
	rm -f $(TARGET) $(PY_BIND_TARGET)

.PHONY: all clean
