CXX ?= g++
CXXFLAGS ?= -O3 -march=native -fno-math-errno -fopenmp -shared -fPIC

TARGET := src/libexact_prop_cpu.so
SRC := src/exact_propagator_cpu.cpp

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) $< -o $@

clean:
	rm -f $(TARGET)
