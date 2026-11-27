// Adapted from a46385a with tile definitions, indexing, and syntax fixes for compilation.
#pragma once
#define TILE_WIDTH 32
namespace v2 {

__global__ void mat_mul_kernel(float *d_A_ptr, float *d_B_ptr, float *d_C_ptr, int C_n_rows, int C_n_cols, int A_n_cols)
{
    assert(TILE_WIDTH == blockDim.x);
    assert(TILE_WIDTH == blockDim.y);
    const int by = blockIdx.y;
    const int bx = blockIdx.x;
    const int ty = threadIdx.y;
    const int tx = threadIdx.x;
    const int row = by*TILE_WIDTH + ty;
    const int col = bx*TILE_WIDTH + tx;

    __shared__ float sh_A[TILE_WIDTH][TILE_WIDTH];
    __shared__ float sh_B[TILE_WIDTH][TILE_WIDTH];

    const int phases = ceil((float)A_n_cols/TILE_WIDTH);

    float value = 0;
    for (int phase = 0; phase < phases; phase++)
    {
        if ((row < C_n_rows) && ((phase * TILE_WIDTH + tx) < A_n_cols))
        {
            sh_A[ty][tx] = d_A_ptr[(row)*A_n_cols + (phase * TILE_WIDTH+tx)];
        } else {
            sh_A[ty][tx] = 0.0f;
        }

        if (((phase * TILE_WIDTH + ty) < A_n_cols) && ( col < C_n_cols)){
            sh_B[ty][tx] = d_B_ptr[(phase*TILE_WIDTH + ty)*C_n_cols + (col)];
        } else{
            sh_B[ty][tx] = 0.0f;
        }
        __syncthreads();

        for (int k_phase = 0; k_phase < TILE_WIDTH; k_phase ++)
        {
            value += sh_A[ty][k_phase] * sh_B[k_phase][tx];
        }
        __syncthreads();
    }
    
    if ((row < C_n_rows) && (col < C_n_cols))
        d_C_ptr[(row)*C_n_cols + (col)] =  1*value + 0*d_C_ptr[(row)*C_n_cols + (col)];
}

void mat_mul_test(float *d_A_ptr, float *d_B_ptr, float *d_C_ptr, int C_n_rows, int C_n_cols, int A_n_cols)
{
    dim3 block(32, 32);
    dim3 dim_grid(ceil(C_n_cols/(float)(32)), ceil(C_n_rows/(float)(32)), 1);
    mat_mul_kernel<<<dim_grid, block>>>(d_A_ptr, d_B_ptr, d_C_ptr, C_n_rows, C_n_cols, A_n_cols);
}
} // namespace v2
#undef TILE_WIDTH
