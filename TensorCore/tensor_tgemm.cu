
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_fp16.h>
using namespace nvcuda;

#define WARP_TILES_M 2
#define WARP_TILES_N 2
#define BLOCK_M 64
#define BLOCK_N 64
#define BLOCK_K 16
#define THREADS 128

// WMMA fragment dimensions
const int WMMA_M = 16;
const int WMMA_N = 16;
const int WMMA_K = 16;

__global__ void tensor_mat_mul_kernel(half *d_A_ptr, half *d_B_ptr, float *d_C_ptr, int C_n_rows, int C_n_cols, int A_n_cols) 
{
    const int tx = threadIdx.x;
    const int warp_id = tx / 32;
    const int warp_y = warp_id / 2;
    const int warp_x = warp_id % 2;

    const int block_row = blockIdx.x * BLOCK_M;
    const int block_col = blockIdx.y * BLOCK_N;

    __shared__ __align__(32) half sh_A[BLOCK_M][BLOCK_K];
    __shared__ __align__(32) half sh_B[BLOCK_K][BLOCK_N];

    static_assert(BLOCK_K % 8 == 0 && BLOCK_N % 8 == 0);
    static_assert(BLOCK_K * BLOCK_N / 8 == THREADS);
    static_assert(BLOCK_M * BLOCK_K / 8 == THREADS);

    const int A_view_ty = tx / (BLOCK_K / 8);
    const int A_view_tx = tx % (BLOCK_K / 8);
    const int B_view_ty = tx / (BLOCK_N / 8);
    const int B_view_tx = tx % (BLOCK_N / 8);

    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, nvcuda::wmma::row_major> a_frag[WARP_TILES_M];
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, nvcuda::wmma::row_major> b_frag[WARP_TILES_N];
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag[WARP_TILES_M][WARP_TILES_N];

    for (int i = 0; i < WARP_TILES_M; i++)
        for (int j = 0; j < WARP_TILES_N; j++)
            wmma::fill_fragment(c_frag[i][j], 0.0f);

    for (int k = 0; k < A_n_cols; k += BLOCK_K) 
    {
        //global -> shared
        *reinterpret_cast<float4*>(&sh_A[A_view_ty][A_view_tx*8]) =
            *reinterpret_cast<const float4*>(&d_A_ptr[(block_row + A_view_ty) * A_n_cols + (k + A_view_tx*8)]);
        *reinterpret_cast<float4*>(&sh_B[B_view_ty][B_view_tx*8]) =
            *reinterpret_cast<const float4*>(&d_B_ptr[(k + B_view_ty) * C_n_cols + (block_col + B_view_tx*8)]);
        __syncthreads();

        for (int i = 0; i < WARP_TILES_M; i++)
            wmma::load_matrix_sync(a_frag[i], &sh_A[warp_y*32 + i*WMMA_M][0], BLOCK_K);

        for (int j = 0; j < WARP_TILES_N; j++)
            wmma::load_matrix_sync(b_frag[j], &sh_B[0][warp_x*32 + j*WMMA_N], BLOCK_N);

        for (int i = 0; i < WARP_TILES_M; i++)
            for (int j = 0; j < WARP_TILES_N; j++)
                wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
        __syncthreads();
    }
    for (int i = 0; i < WARP_TILES_M; i++)
    {
        for (int j = 0; j < WARP_TILES_N; j++) {
            wmma::store_matrix_sync(&d_C_ptr[(block_row + warp_y*32 + i*WMMA_M) * C_n_cols + (block_col + warp_x*32 + j*WMMA_N)],
                                    c_frag[i][j], C_n_cols, wmma::mem_row_major);
        }
    }
}

void naive_tensor_tgemm(half *d_A_ptr, half *d_B_ptr, float *d_C_ptr, int C_n_rows, int C_n_cols, int A_n_cols)
{
    // Kernel execution
    dim3 dim_block(THREADS);
    dim3 dim_grid(C_n_rows / BLOCK_M, C_n_cols / BLOCK_N);
    tensor_mat_mul_kernel<<<dim_grid, dim_block>>>(d_A_ptr, d_B_ptr, d_C_ptr, C_n_rows, C_n_cols, A_n_cols);
}

int main()
{
    const int M = 256, K = 128, N = 192;   // NEW: multiples of 16

    float *h_A = (float*)malloc(M*K*sizeof(float));
    float *h_B = (float*)malloc(K*N*sizeof(float));
    float *h_C = (float*)malloc(M*N*sizeof(float));
    half  *h_A_half = (half*)malloc(M*K*sizeof(half));   // NEW
    half  *h_B_half = (half*)malloc(K*N*sizeof(half));   // NEW

    for (int i = 0; i < M*K; i++) { h_A[i] = rand()/(float)RAND_MAX; h_A_half[i] = __float2half(h_A[i]); }  // NEW
    for (int i = 0; i < K*N; i++) { h_B[i] = rand()/(float)RAND_MAX; h_B_half[i] = __float2half(h_B[i]); }  // NEW

    half *d_A, *d_B; float *d_C;                          // NEW: A, B are half
    cudaMalloc((void**)&d_A, M*K*sizeof(half));
    cudaMalloc((void**)&d_B, K*N*sizeof(half));
    cudaMalloc((void**)&d_C, M*N*sizeof(float));

    cudaMemcpy(d_A, h_A_half, M*K*sizeof(half), cudaMemcpyHostToDevice);  // NEW: copy the half arrays
    cudaMemcpy(d_B, h_B_half, K*N*sizeof(half), cudaMemcpyHostToDevice);

    naive_tensor_tgemm(d_A, d_B, d_C, M, N, K);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { printf("Kernel launch failed: %s\n", cudaGetErrorString(err)); return 1; }

    cudaMemcpy(h_C, d_C, M*N*sizeof(float), cudaMemcpyDeviceToHost);

    int errors = 0;
    for (int r = 0; r < M; r++)
        for (int c = 0; c < N; c++)
        {
            float expected = 0;
            for (int k = 0; k < K; k++)   // NEW: use the rounded values the GPU saw
                expected += __half2float(h_A_half[r*K + k]) * __half2float(h_B_half[k*N + c]);
            if (fabsf(expected - h_C[r*N + c]) > 1e-2f * fabsf(expected)) errors++;  // NEW: relative tolerance
        }
    printf(errors == 0 ? "PASSED\n" : "FAILED: %d wrong elements\n", errors);

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_C); free(h_A_half); free(h_B_half);
    return errors != 0;
}