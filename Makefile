CXX = g++
CXXFLAGS = -O3 -std=c++17 -fopenmp

all: sequential openmp_diagonal openmp_tiled

sequential: src/sequential/main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

openmp_diagonal: src/openmp/diagonal.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

openmp_tiled: src/openmp/tiled.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

clean:
	rm -f sequential openmp_diagonal openmp_tiled

.PHONY: all clean
