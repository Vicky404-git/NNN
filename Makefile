CXX      := g++
CXXFLAGS := -O3 -march=native -std=c++17 -Wall -Wextra -Iinclude

TARGET   := build/neurvana
BENCH    := build/bench

all: $(TARGET)

$(TARGET): src/main.cpp include/*.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) src/main.cpp -o$(TARGET)

run: $(TARGET)
	./$(TARGET)

bench: scratch/bench.cpp include/tensor.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) scratch/bench.cpp -o$(BENCH)
	./$(BENCH)

clean:
	rm -rf build
