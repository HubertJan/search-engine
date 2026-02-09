CXX := g++
CXXFLAGS := -std=c++20 -fPIC -O3 -static-libstdc++ -static-libgcc
LDFLAGS := -lstemmer

SRC_DIR := src/index_engine
SRC := $(SRC_DIR)/build_inverted_index.cpp
TARGET := $(SRC_DIR)/build_inverted_index

IDX_SRC := $(SRC_DIR)/inverted_index.cpp
IDX_TARGET := $(SRC_DIR)/inverted_index

PYTHON_INCLUDE := -I$(HOME)/.local/share/uv/python/cpython-3.13.9-linux-x86_64-gnu/include/python3.13
PYBIND11_INCLUDE := -I.venv/lib/python3.13/site-packages/pybind11/include

PY_BIND_SRC := $(SRC_DIR)/py_tokenizer.cpp $(SRC_DIR)/tokenizer.cpp
PY_BIND_TARGET := .venv/lib/python3.13/site-packages/se_tokenizer.so

all: $(TARGET) $(IDX_TARGET) $(PY_BIND_TARGET)

# Main executable
$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

$(IDX_TARGET): $(IDX_SRC)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

# Python bindings
# $(PY_BIND_TARGET): $(PY_BIND_SRC)
# 	$(CXX) $(CXXFLAGS) -shared $(PY_BIND_SRC) -o $@ $(LDFLAGS) $(PYTHON_INCLUDE) $(PYBIND11_INCLUDE)

clean:
	rm -f $(TARGET) $(PY_BIND_TARGET)

.PHONY: all clean
