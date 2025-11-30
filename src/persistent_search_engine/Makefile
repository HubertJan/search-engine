CXX := g++
CXXFLAGS := -std=c++20 -I/usr/include/CLucene -Wno-deprecated-declarations
LDFLAGS := -lclucene-core -lclucene-shared -lstemmer

SRC := src/persistent_search_engine/build_inverted_index.cpp
TARGET := src/persistent_search_engine/build_inverted_index

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(SRC) $(LDFLAGS)

clean:
	rm -f $(TARGET)

.PHONY: all clean
