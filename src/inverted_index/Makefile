CXX := g++
CXXFLAGS := -std=c++20 -fPIC -O3

# Detect OS and set appropriate flags
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Linux)
    CXXFLAGS += -static-libstdc++ -static-libgcc
    LDFLAGS := -lstemmer
else ifeq ($(UNAME_S),Darwin)
    CXXFLAGS += -I/opt/homebrew/include
    LDFLAGS := -L/opt/homebrew/lib -lstemmer
endif

SRC := build_inverted_index.cpp
TARGET := build_inverted_index

all: $(TARGET)

# Main executable
$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

clean:
	rm -f $(TARGET)

.PHONY: all clean
