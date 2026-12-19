
CXX = g++
CXXFLAGS = -O3 -std=c++17 -fopenmp

all: sequential

sequential: src/sequential/main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

clean:
	rm -f sequential

.PHONY: all clean
