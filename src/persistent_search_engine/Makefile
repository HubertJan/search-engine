CXX := g++
CXXFLAGS := -std=c++20 -I/usr/include/CLucene -Wno-deprecated-declarations
LDFLAGS := -lclucene-core -lclucene-shared -lstemmer

SRC := src/persistent_search_engine/tokenize_msmarco.cpp
TARGET := test

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(SRC) $(LDFLAGS)

clean:
	rm -f $(TARGET)

.PHONY: all clean
