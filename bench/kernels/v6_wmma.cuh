#pragma once
namespace v6 {
using namespace nvcuda;


#define WARP_TILES_M 2
#define WARP_TILES_N 2
#define BLOCK_M 64
#define BLOCK_N 64
#define BLOCK_K 16
#define THREADS 128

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

    const int A_view_ty = tx / BLOCK_K, A_view_tx = tx % BLOCK_K;
    const int stride_A  = THREADS / BLOCK_K;
    const int stride_B  = THREADS / BLOCK_N;
    const int B_view_ty = tx / BLOCK_N, B_view_tx = tx % BLOCK_N;

    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, nvcuda::wmma::row_major> a_frag[WARP_TILES_M];
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, nvcuda::wmma::row_major> b_frag[WARP_TILES_N];
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag[WARP_TILES_M][WARP_TILES_N];

    for (int i = 0; i < WARP_TILES_M; i++)
        for (int j = 0; j < WARP_TILES_N; j++)
            wmma::fill_fragment(c_frag[i][j], 0.0f);

    for (int k = 0; k < A_n_cols; k += BLOCK_K) 
    {
        for (int off = 0; off < BLOCK_M; off += stride_A)
            sh_A[off + A_view_ty][A_view_tx] = d_A_ptr[(block_row + off + A_view_ty) * A_n_cols + (k + A_view_tx)];
        for (int off = 0; off < BLOCK_K; off += stride_B)
            sh_B[off + B_view_ty][B_view_tx] = d_B_ptr[(k + off + B_view_ty) * C_n_cols + (block_col + B_view_tx)];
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
    dim3 dim_block(THREADS);
    dim3 dim_grid(C_n_rows / BLOCK_M, C_n_cols / BLOCK_N);
    tensor_mat_mul_kernel<<<dim_grid, dim_block>>>(d_A_ptr, d_B_ptr, d_C_ptr, C_n_rows, C_n_cols, A_n_cols);
}
} // namespace v6
#undef WARP_TILES_M
#undef WARP_TILES_N
#undef BLOCK_M
#undef BLOCK_N
#undef BLOCK_K
#undef THREADS
