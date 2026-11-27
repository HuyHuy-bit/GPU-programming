# CUDA matrix multiplication

Seven CUDA kernels compute `C = A × B`. The [FP32 versions](MatMul/MatMul.cu) progress from one output per thread to shared-memory tiling, thread coarsening, and vectorized loads. The [tensor-core versions](TensorCore/tensor_tgemm.cu) use FP16 inputs and FP32 accumulation. The [benchmark kernels](bench/kernels/) include all seven versions.

## Benchmark results

On an RTX 5060 Laptop GPU, all seven kernels passed elementwise checks against cuBLAS at six square matrix sizes from 128 to 4096. The benchmark uses three warm-up launches and reports the median of 20 timed launches.

| Kernel at N = 4096 | Throughput | cuBLAS at the same precision |
|---|---:|---:|
| v5 · FP32 with 128-bit loads | 6.39 TFLOPS | 6.32 TFLOPS |
| v7 · WMMA with 128-bit loads | 16.79 TFLOPS | 28.42 TFLOPS |

The cuBLAS FP32 result dropped from 9.64 TFLOPS at N = 2048 to 6.32 at N = 4096. At 2048, v5 reached 65.8% of cuBLAS. [Full measurements](results/gemm_results.csv) · [Per-version summary](results/summary.csv)

![Kernel and cuBLAS throughput by matrix size and precision](results/figures/fig1_gflops_vs_size.png)

![Throughput at N = 4096, from the naive FP32 kernel through vectorized WMMA](results/figures/fig2_per_commit_bar.png)

<details>
<summary>cuBLAS comparison and FP32 roofline</summary>

![Each kernel’s throughput as a percentage of cuBLAS at the same input precision](results/figures/fig3_pct_cublas.png)

![Throughput by arithmetic intensity with the GPU’s FP32 compute ceiling and DRAM bandwidth limit](results/figures/fig4_roofline.png)

</details>

## Run the benchmark

From the repository root, build and run on a tensor-core GPU with the CUDA toolkit and cuBLAS installed.

```bash
make -C bench run
```

The benchmark writes CSVs to `results/`. To regenerate the [figures](results/figures/) and summary in MATLAB, run `run('matlab/plot_gemm_perf.m')` from the repository root.
