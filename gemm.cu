#include "bench.cuh"
#include <vector>
#include <cublas_v2.h>



/*
/////////// NAIVE Kernel of Matrix Multiplication ///////////
__global__ void gemm_naive(const float* A, const float* B, float* C, int N)
{
    int col = threadIdx.x + blockIdx.x * blockDim.x;
    int row = threadIdx.y + blockIdx.y * blockDim.y;

    if(row < N && col < N)
    {
        float sum = 0.0f;
        for(int k=0; k<N; k++)
        {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}
//////////////////////////////////////////////////////////////
*/


#define BM 128    // tile height — rows of C per block
#define BN 128    // tile width — cols of C per block
#define BK 8    // tile depth — the k-step size
#define TM 8     // rows per thread
#define TN 8    // columns per thread



////// Shared Memory Tiling of Matrix Multiplication /////////

__global__ void gemm_1d(const float* A, const float* B, float* C, int N)
{
    __shared__ float sA[BM][BK];
    __shared__ float sB[BK][BN];

    int threadCol = (threadIdx.x % (BN / TN)) * TN;   // 0,8,16,...,120
    int threadRow = (threadIdx.x / (BN / TN)) * TM;   // 0,8,16,...,120
    

    int aRow = threadIdx.x / BK;
    int aCol = threadIdx.x % BK;
    int bRow = threadIdx.x / BN;
    int bCol = threadIdx.x % BN;

    // where this block's tile starts in the big matrices
    int blockRow = blockIdx.y * BM;
    int blockCol = blockIdx.x * BN;

    float sums[TM][TN] = {0.0f};

    for (int t = 0; t < N / BK; t++)
    {
        for(int offset = 0; offset < BM; offset += 32)
        {
            sA[aRow + offset][aCol] = A[(blockRow + aRow + offset)*N + (t * BK + aCol)];
        }

        for(int offset = 0; offset < BK; offset += 2)
        {
            sB[bRow + offset][bCol] = B[(t * BK + bRow + offset) * N + (blockCol + bCol)];
        }

        
        // load sB — 4 iterations, step 8
        __syncthreads();

        for (int k = 0; k < BK; k++)
        {
            float avals[TM];
            float bvals[TN];
            
            for (int i = 0; i < TM; i++)
            {
                avals[i] = sA[threadRow + i][k];
            }


            for (int j = 0; j < TN; j++)
            {
                bvals[j] = sB[k][threadCol + j];
            }

            for (int i=0; i<TM; i++)
            {
                for(int j=0; j<TN; j++)
                {
                    sums[i][j] += avals[i] * bvals[j];
                }
            }

                
        }

        __syncthreads();
    }

    for (int i=0; i<TM; i++)
        {
            for (int j=0; j<TN; j++)
            {
                C[(blockRow + threadRow + i) * N + blockCol + threadCol + j] = sums[i][j];
            }
        }

}




int main()
{

    const int N = 2048;

    const size_t bytes = N * N * sizeof(float);

    std::vector<float> h_A(N*N);
    std::vector<float> h_B(N*N);
    std::vector<float> h_C(N*N);
    

    for(int i=0; i<N * N; i++)
    {
        h_A[i] = i % 10;
        h_B[i] = i % 7;
    }

    float *d_A, *d_B, *d_C;
    CHECK_CUDA(cudaMalloc(&d_A, bytes));
    CHECK_CUDA(cudaMalloc(&d_B, bytes));
    CHECK_CUDA(cudaMalloc(&d_C, bytes));
    

    CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));

    




////////////Timing and Performance for the shared Kenrel///////////////////

    cudaEvent_t start, stop;

    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    dim3 threads(256);
    dim3 blocks(N / BN, N / BM);

    for (int i=0; i<5; i++)
    {
        gemm_1d<<<blocks, threads>>>(d_A, d_B, d_C, N);
    }

    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(start));

    for (int i=0; i<20; i++)
    {
        gemm_1d<<<blocks, threads>>>(d_A, d_B, d_C, N);
    }

    CHECK_CUDA(cudaGetLastError());

    CHECK_CUDA(cudaEventRecord(stop));

    CHECK_CUDA(cudaEventSynchronize(stop));

    float total_ms;

    CHECK_CUDA(cudaEventElapsedTime(&total_ms, start, stop));

    total_ms = total_ms / 20;

////////////////////////////////////////////////////////////////////////




/////////////// Timing and Performance for cuBLAS///////////////////////

    cudaEvent_t start1, stop1;

    cublasHandle_t handle;
    cublasCreate(&handle);

    CHECK_CUDA(cudaEventCreate(&start1));
    CHECK_CUDA(cudaEventCreate(&stop1));

    float alpha = 1.0f, beta = 0.0f;

    for (int i=0; i<5; i++)
    {
        cublasSgemm(handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        N, N, N,
        &alpha,
        d_B, N,
        d_A, N,
        &beta,
        d_C, N);
    }

    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(start1));

    for (int i=0; i<20; i++)
    {
        cublasSgemm(handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        N, N, N,
        &alpha,
        d_B, N,
        d_A, N,
        &beta,
        d_C, N);
    }

    CHECK_CUDA(cudaGetLastError());

    CHECK_CUDA(cudaEventRecord(stop1));

    CHECK_CUDA(cudaEventSynchronize(stop1));

    float cublas_ms;

    CHECK_CUDA(cudaEventElapsedTime(&cublas_ms, start1, stop1));

    cublas_ms = cublas_ms / 20;

/////////////////////////////////////////////////////////////////////////////


    double flops = 2.0 * N * N * N;

    double gflops_1D = flops / (total_ms/1000.0) / 1e9;

    double cublas_gflops = flops / (cublas_ms/1000.0) / 1e9;

    CHECK_CUDA(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost));

    bool check=true;

    for(int row=0; row<20; row++)
    {
        for(int col =0; col<20; col++)
        {
            float expected = 0.0f;
            for(int k=0; k < N; k++)
            {
                expected += h_A[row * N + k] * h_B[k * N + col];
            }

            if(h_C[row * N + col] != expected) check=false;
        }
    }

    if(check) std::cout<<"Verification Passed\n";
    else std::cout<<"Verification Failed\n";

    

    std::cout << "2D GEMM Throughput: " << gflops_1D <<"\n" ;
    std::cout << "cuBLAS Throughput: " << cublas_gflops<<"\n" ;
    

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaEventDestroy(start1);
    cudaEventDestroy(stop1);
    cublasDestroy(handle);

    return 0;


}