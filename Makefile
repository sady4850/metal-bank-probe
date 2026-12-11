CXX ?= clang++
CXXFLAGS ?= -std=c++20 -O2 -Wall -Wextra -fobjc-arc

probe: probe.mm
	$(CXX) $(CXXFLAGS) $< -framework Metal -framework Foundation -o $@

clean:
	rm -f probe

.PHONY: clean
