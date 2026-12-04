CXX      := g++
CXXFLAGS := -O3 -march=native -std=c++17 -Wall -Wextra -Iinclude

TARGET   := build/neurvana
TEST     := build/test_nnn
BENCH    := build/bench

all: $(TARGET) $(TEST)

$(TARGET): src/main.cpp include/*.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) src/main.cpp -o $(TARGET)

$(TEST): tests/test_nnn.cpp include/*.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) tests/test_nnn.cpp -o $(TEST)

run: $(TARGET)
	./$(TARGET)

bench: scratch/bench.cpp include/tensor.hpp include/bitnet.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) scratch/bench.cpp -o $(BENCH)
	./$(BENCH)

parity: $(TARGET)
	uv run --with torch --with numpy tests/test_python_export.py

test: $(TEST) parity
	./$(TEST)

clean:
	rm -f $(TARGET) $(TEST) $(BENCH)

.PHONY: all run bench parity test clean
