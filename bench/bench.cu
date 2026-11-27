#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cublas_v2.h>

#include "kernels/v1_naive.cuh"
#include "kernels/v2_tiled.cuh"
#include "kernels/v3_coarse1d.cuh"
#include "kernels/v4_coarse2d.cuh"
#include "kernels/v5_vec4.cuh"
#include "kernels/v6_wmma.cuh"
#include "kernels/v7_wmma_vec.cuh"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "%s:%d cuBLAS status %d\n", __FILE__, __LINE__, (int)s_); exit(1); } } while (0)

static cublasHandle_t handle;
static float *dA, *dB, *dC;
static half *dAh, *dBh;

// cuBLAS reads column-major matrices, so compute Cᵀ = Bᵀ × Aᵀ.
static void cublas_f32(float *A, float *B, float *C, int M, int N, int K)
{
    const float one = 1.f, zero = 0.f;
    CB(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, B, N, A, K, &zero, C, N));
}
static void cublas_f16(half *A, half *B, float *C, int M, int N, int K)
{
    const float one = 1.f, zero = 0.f;
    CB(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, B, CUDA_R_16F, N, A, CUDA_R_16F, K,
                    &zero, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

// Run each cuBLAS reference first so later kernels can use its output and timing.
struct Version {
    const char *name, *commit;
    void (*f32)(float*, float*, float*, int, int, int);
    void (*f16)(half*, half*, float*, int, int, int);
};
static const Version versions[] = {
    {"cublas_sgemm",   "reference",       cublas_f32,         nullptr},
    {"v1_naive",       "4f29501",         v1::mat_mul_test,   nullptr},
    {"v2_tiled",       "a46385a(fixed)",  v2::mat_mul_test,   nullptr},
    {"v3_coarse1d",    "4a8d889",         v3::mat_mul_test,   nullptr},
    {"v4_coarse2d",    "6b9d403+bf925dc", v4::mat_mul_test,   nullptr},
    {"v5_vec4",        "58f694c",         v5::mat_mul_test,   nullptr},
    {"cublas_gemmex",  "reference",       nullptr,            cublas_f16},
    {"v6_wmma",        "7875851",         nullptr,            v6::naive_tensor_tgemm},
    {"v7_wmma_vec",    "d9c95fe",         nullptr,            v7::naive_tensor_tgemm},
};

static void launch(const Version &v, int M, int N, int K)
{
    if (v.f32) v.f32(dA, dB, dC, M, N, K); else v.f16(dAh, dBh, dC, M, N, K);
}

// The FP32 kernels read 0 * C, which propagates NaNs from uninitialized memory.
static std::vector<float> time_version(const Version &v, int M, int N, int K, int warmup, int reps)
{
    CK(cudaMemset(dC, 0, (size_t)M * N * sizeof(float)));
    for (int i = 0; i < warmup; i++) launch(v, M, N, K);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    cudaEvent_t s, e;
    CK(cudaEventCreate(&s)); CK(cudaEventCreate(&e));
    std::vector<float> ms(reps);
    for (float &t : ms) {
        CK(cudaEventRecord(s)); launch(v, M, N, K); CK(cudaEventRecord(e));
        CK(cudaEventSynchronize(e)); CK(cudaEventElapsedTime(&t, s, e));
    }
    CK(cudaGetLastError());
    CK(cudaEventDestroy(s)); CK(cudaEventDestroy(e));
    std::sort(ms.begin(), ms.end());
    return ms;
}

// FP32 lanes per SM from the CUDA Programming Guide arithmetic throughput table.
static int fp32_cores_per_sm(int major, int minor)
{
    if (major == 6) return minor == 0 ? 64 : 128;
    if (major == 7 || (major == 8 && minor == 0)) return 64;
    if (major >= 8) return 128;
    fprintf(stderr, "warning: unknown compute capability %d.%d, assuming 128 FP32 lanes/SM\n", major, minor);
    return 128;
}

int main(int argc, char **argv)
{
    // WMMA kernels require full 64 × 64 output tiles and K divisible by 16.
    const std::string out = argc > 1 ? argv[1] : "results";
    std::filesystem::create_directories(out);
    const std::vector<int> sizes = {128, 256, 512, 1024, 2048, 4096};
    const int WARMUP = 3, REPS = 20;
    const size_t max_elems = (size_t)sizes.back() * sizes.back();

    int dev = 0, sms, clk_khz, mem_khz, bus_bits;
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    CK(cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, dev));
    CK(cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, dev));
    CK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev));
    const int cores = fp32_cores_per_sm(p.major, p.minor);
    const double peak_gflops = 2.0 * sms * cores * clk_khz / 1e6;
    const double bw_gbs = 2.0 * mem_khz * (bus_bits / 8.0) / 1e6;
    FILE *fd = fopen((out + "/device.csv").c_str(), "w");
    fprintf(fd, "name,cc,sms,clock_mhz,fp32_cores_per_sm,peak_fp32_gflops,dram_bw_gbs\n");
    fprintf(fd, "%s,%d.%d,%d,%.0f,%d,%.1f,%.1f\n", p.name, p.major, p.minor, sms, clk_khz / 1e3, cores, peak_gflops, bw_gbs);
    fclose(fd);
    printf("%s (cc %d.%d): FP32 peak %.0f GFLOPS, DRAM %.0f GB/s\n", p.name, p.major, p.minor, peak_gflops, bw_gbs);

    std::vector<float> hA(max_elems), hB(max_elems), hC(max_elems), ref[2] = {std::vector<float>(max_elems), std::vector<float>(max_elems)};
    std::vector<half> hAh(max_elems), hBh(max_elems);
    srand(0);
    for (size_t i = 0; i < max_elems; i++) {
        hA[i] = rand() / (float)RAND_MAX; hAh[i] = __float2half(hA[i]);
        hB[i] = rand() / (float)RAND_MAX; hBh[i] = __float2half(hB[i]);
    }

    CK(cudaMalloc(&dA, max_elems * sizeof(float)));  CK(cudaMalloc(&dB, max_elems * sizeof(float)));
    CK(cudaMalloc(&dAh, max_elems * sizeof(half)));  CK(cudaMalloc(&dBh, max_elems * sizeof(half)));
    CK(cudaMalloc(&dC, max_elems * sizeof(float)));
    CK(cudaMemcpy(dA, hA.data(), max_elems * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dB, hB.data(), max_elems * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dAh, hAh.data(), max_elems * sizeof(half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dBh, hBh.data(), max_elems * sizeof(half), cudaMemcpyHostToDevice));
    CB(cublasCreate(&handle));

    FILE *fr = fopen((out + "/gemm_results.csv").c_str(), "w");
    fprintf(fr, "version,commit,precision,M,N,K,median_ms,min_ms,gflops,pct_cublas,max_rel_err,passed\n");
    printf("%-14s %-16s %6s %10s %10s %9s %10s %s\n", "version", "commit", "N", "median_ms", "GFLOPS", "%cuBLAS", "rel_err", "ok");

    for (int n : sizes) {
        const int M = n, N = n, K = n;
        const double flops = 2.0 * M * N * K;
        double ref_ms[2] = {0, 0};
        for (const Version &v : versions) {
            const int h = v.f16 != nullptr;
            if (h && p.major < 7) continue;

            std::vector<float> ms = time_version(v, M, N, K, WARMUP, REPS);
            const double med = ms[ms.size() / 2], gflops = flops / (med * 1e-3) / 1e9;
            CK(cudaMemcpy(hC.data(), dC, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));

            const bool is_ref = std::string(v.commit) == "reference";
            if (is_ref) { std::copy(hC.begin(), hC.begin() + (size_t)M * N, ref[h].begin()); ref_ms[h] = med; }

            // Treat NaNs as failures even though ordered comparisons with them are false.
            double err = 0;
            for (size_t i = 0; i < (size_t)M * N; i++) {
                const double d = fabsf(hC[i] - ref[h][i]) / (fabsf(ref[h][i]) + 1e-6);
                if (!(d <= err)) err = isnan(d) ? INFINITY : d;
            }
            const bool ok = err <= (h ? 1e-2 : 1e-3);

            fprintf(fr, "%s,%s,%s,%d,%d,%d,%.6f,%.6f,%.2f,%.2f,%.3e,%d\n", v.name, v.commit, h ? "fp16" : "fp32",
                    M, N, K, med, ms[0], gflops, 100.0 * ref_ms[h] / med, err, ok);
            printf("%-14s %-16s %6d %10.4f %10.1f %8.1f%% %10.2e %s\n", v.name, v.commit, n, med, gflops,
                   100.0 * ref_ms[h] / med, err, ok ? "PASS" : "FAIL");
        }
    }
    fclose(fr);

    CB(cublasDestroy(handle));
    cudaFree(dA); cudaFree(dB); cudaFree(dAh); cudaFree(dBh); cudaFree(dC);
    printf("wrote %s/gemm_results.csv and %s/device.csv\n", out.c_str(), out.c_str());
    return 0;
}
