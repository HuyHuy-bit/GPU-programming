ARCH ?= native

gemm_bench: bench.cu $(wildcard kernels/*.cuh)
	nvcc -O3 -std=c++17 -arch=$(ARCH) -lineinfo -o $@ bench.cu -lcublas

run: gemm_bench
	./gemm_bench ../results

clean:
	rm -f gemm_bench

.PHONY: run clean
