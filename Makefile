CXX ?= c++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -ffp-contract=off
all: src/transitions.so src/one_step.so src/distinct.so src/quant_eval_kernels.so src/terminal.so
src/quant_eval_kernels.so: src/quantile.cpp
	$(CXX) $(CXXFLAGS) -shared -fPIC $< -o $@
src/%.so: src/%.cpp
	$(CXX) $(CXXFLAGS) -shared -fPIC $< -o $@
clean:
	rm -f sampler/race_rows.so src/transitions.so src/one_step.so src/distinct.so src/quant_eval_kernels.so src/terminal.so

BOOST_CPPFLAGS ?=
native: sampler/race_rows.so
sampler/race_rows.so: sampler/native.cpp
	$(CXX) $(CXXFLAGS) $(BOOST_CPPFLAGS) -shared -fPIC $< -o $@
