#include <stdio.h>          // printf
#include <stdlib.h>         // malloc, free, rand
#include <cuda_runtime.h>   // cudaMalloc, cudaMemcpy, ... (nvcc adds it anyway, but be explicit)

#define COARSE_FACTOR 8
#define tiles_A_rows 64
#define tiles_A_cols 8
#define tiles_B_cols 64

//GPU code
__global__ void mat_mul_kernel(float *d_A_ptr, float *d_B_ptr, float *d_C_ptr, int C_n_rows, int C_n_cols, int A_n_cols)
{
    const int by = blockIdx.y;
    const int bx = blockIdx.x;
    const int tx = threadIdx.x;
    //1D->2D loading
    const int A_view_ty = tx/tiles_A_cols;
    const int A_view_tx = tx % tiles_A_cols;
    
    const int B_view_ty = tx/tiles_B_cols;
    const int B_view_tx = tx % tiles_B_cols;
    //C[row][col]
    const int row = tiles_A_rows*by + COARSE_FACTOR * (tx/tiles_B_cols);
    const int col = tiles_B_cols*bx + (tx % tiles_B_cols);

    //allocating shared memory
    __shared__ float sh_A[tiles_A_rows][tiles_A_cols];
    __shared__ float sh_B[tiles_A_cols][tiles_B_cols];

    const int phases = ceil((float)A_n_cols/tiles_A_cols);

    //matmul
    float value[COARSE_FACTOR] = {0.0f};
    for (int phase = 0; phase < phases; phase++)
    {
        //load tiles
        if((by * tiles_A_rows + A_view_ty < C_n_rows) && ((phase * tiles_A_cols + A_view_tx) < A_n_cols))
            sh_A[A_view_ty][A_view_tx] = d_A_ptr[(by*tiles_A_rows + A_view_ty)*A_n_cols + (phase*tiles_A_cols + A_view_tx)];
        else{
            sh_A[A_view_ty][A_view_tx] = 0.0f;
        }
        if (((phase * tiles_A_cols + B_view_ty) < A_n_cols) && (bx*tiles_B_cols + B_view_tx < C_n_cols))
        {
            sh_B[B_view_ty][B_view_tx] = d_B_ptr[(phase*tiles_A_cols + B_view_ty)*C_n_cols + (bx*tiles_B_cols + B_view_tx)];
        }
        else{
            sh_B[B_view_ty][B_view_tx] = 0.0f;
        }
        __syncthreads();

        for(int k = 0; k < tiles_A_cols; k++)
        {
            float B_val_register = sh_B[k][B_view_tx];
            for (int c = 0; c < COARSE_FACTOR; c++)
            {
                value[c] += sh_A[B_view_ty*COARSE_FACTOR+c][k] * B_val_register;  
            }
        }
        __syncthreads();
    }

    //assign
    for (int c = 0; c < COARSE_FACTOR; ++c)
  {
    if ((row+c < C_n_rows) && (col < C_n_cols))
      d_C_ptr[(row+c)*C_n_cols + (col)] = 1*value[c] + 0*d_C_ptr[(row+c)*C_n_cols + (col)];
  } 
}

void mat_mul_test(float *d_A_ptr, float *d_B_ptr, float *d_C_ptr, int C_n_rows, int C_n_cols, int A_n_cols)
{
    //Kernel Execution
    dim3 block(tiles_A_rows*tiles_B_cols/COARSE_FACTOR);
    dim3 dim_grid(ceil(C_n_cols/(float)(tiles_B_cols)), ceil(C_n_rows/(float)(tiles_A_rows)));
    mat_mul_kernel<<<dim_grid, block>>>(d_A_ptr, d_B_ptr, d_C_ptr, C_n_rows, C_n_cols, A_n_cols);
}

int main()
{
    // Sizes: A is (M x K), B is (K x N), C is (M x N)
    const int M = 100, K = 70, N = 50;

    // 1. Allocate host (CPU) memory
    float *h_A = (float*)malloc(M*K*sizeof(float));
    float *h_B = (float*)malloc(K*N*sizeof(float));
    float *h_C = (float*)malloc(M*N*sizeof(float));

    // 2. Fill A and B with random numbers in [0, 1]
    for (int i = 0; i < M*K; i++) h_A[i] = rand() / (float)RAND_MAX;
    for (int i = 0; i < K*N; i++) h_B[i] = rand() / (float)RAND_MAX;

    // 3. Allocate device (GPU) memory
    float *d_A, *d_B, *d_C;
    cudaMalloc((void**)&d_A, M*K*sizeof(float));
    cudaMalloc((void**)&d_B, K*N*sizeof(float));
    cudaMalloc((void**)&d_C, M*N*sizeof(float));

    // 4. Copy inputs CPU -> GPU
    cudaMemcpy(d_A, h_A, M*K*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, K*N*sizeof(float), cudaMemcpyHostToDevice);

    // 5. Launch the kernel (via your wrapper)
    mat_mul_test(d_A, d_B, d_C, M, N, K);

    // 6. Check the launch worked
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        printf("Kernel launch failed: %s\n", cudaGetErrorString(err));
        return 1;
    }

    // 7. Copy result GPU -> CPU (this also waits for the kernel to finish)
    cudaMemcpy(h_C, d_C, M*N*sizeof(float), cudaMemcpyDeviceToHost);

    // 8. Verify against a simple CPU matmul
    int errors = 0;
    for (int r = 0; r < M; r++)
    {
        for (int c = 0; c < N; c++)
        {
            float expected = 0;
            for (int k = 0; k < K; k++)
                expected += h_A[r*K + k] * h_B[k*N + c];
            if (fabsf(expected - h_C[r*N + c]) > 1e-3f) errors++;
        }
    }
    printf(errors == 0 ? "PASSED\n" : "FAILED: %d wrong elements\n", errors);

    // 9. Free memory
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_C);
    return errors != 0;
}