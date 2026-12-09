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
#define BN 256    // tile width — cols of C per block
#define BK 8    // tile depth — the k-step size
#define TM 8     // rows per thread
#define TN 16    // columns per thread



////// Shared Memory Tiling of Matrix Multiplication /////////

__global__ void gemm_2d(const float* A, const float* B, float* C, int N)
{
    __shared__ float sA[2][BK][BM];
    __shared__ float sB[2][BK][BN];

    int threadCol = (threadIdx.x % (BN / TN)) * TN;   // 0,8,16,...,120
    int threadRow = (threadIdx.x / (BN / TN)) * TM;   // 0,8,16,...,120
    

    int aRow = threadIdx.x / (BK/4);
    int aCol = (threadIdx.x % (BK/4)) * 4;
    int bRow = threadIdx.x / (BN / 4);
    int bCol = (threadIdx.x % (BN/4)) * 4;

    // where this block's tile starts in the big matrices
    int blockRow = blockIdx.y * BM;
    int blockCol = blockIdx.x * BN;

    float sums[TM][TN] = {0.0f};
    float4 tmpA = *reinterpret_cast<const float4*>(&A[(blockRow + aRow)*N + (0 * BK + aCol)]);

    sA[0][aCol + 0][aRow] = tmpA.x;
    sA[0][aCol + 1][aRow] = tmpA.y;
    sA[0][aCol + 2][aRow] = tmpA.z;
    sA[0][aCol + 3][aRow] = tmpA.w;

    for (int offset = 0; offset < BK; offset += 4)
    {
        float4 tmpB = *reinterpret_cast<const float4*>(&B[(0 * BK + (bRow+offset)) * N + (blockCol + bCol)]);

        sB[0][bRow + offset][bCol + 0] = tmpB.x;
        sB[0][bRow + offset][bCol + 1] = tmpB.y;
        sB[0][bRow + offset][bCol + 2] = tmpB.z;
        sB[0][bRow + offset][bCol + 3] = tmpB.w;
        
    }

    __syncthreads();


    for (int t = 0; t < N / BK; t++)
    {

        int cur = t % 2;
        int nxt = 1 - cur;
        // sA load — 256 threads, each loads 4 floats, covers all 128x8 in one pass
        float4 tmpA;
        if((t+1) < N/BK) tmpA = *reinterpret_cast<const float4*>(&A[(blockRow + aRow)*N + ((t+1) * BK + aCol)]);


        float4 tmpB0, tmpB1;

        if ((t+1) < N/BK)
        {
            tmpB0 = *reinterpret_cast<const float4*>(&B[((t+1) * BK + bRow + 0) * N + (blockCol + bCol)]);
            tmpB1 = *reinterpret_cast<const float4*>(&B[((t+1) * BK + bRow + 4) * N + (blockCol + bCol)]);
        }


        for (int k = 0; k < BK; k++)
        {
            float avals[TM];
            float bvals[TN];
            
        *reinterpret_cast<float4*>(&avals[0]) =
            *reinterpret_cast<const float4*>(&sA[cur][k][threadRow + 0]);
            
        *reinterpret_cast<float4*>(&avals[4]) =
            *reinterpret_cast<const float4*>(&sA[cur][k][threadRow + 4]);

        *reinterpret_cast<float4*>(&bvals[0]) =
            *reinterpret_cast<const float4*>(&sB[cur][k][threadCol + 0]);
            
        *reinterpret_cast<float4*>(&bvals[4]) =
            *reinterpret_cast<const float4*>(&sB[cur][k][threadCol + 4]);

        *reinterpret_cast<float4*>(&bvals[8]) =
            *reinterpret_cast<const float4*>(&sB[cur][k][threadCol + 8]);

        *reinterpret_cast<float4*>(&bvals[12]) =
            *reinterpret_cast<const float4*>(&sB[cur][k][threadCol + 12]);


            for (int i=0; i<TM; i++)
            {
                for(int j=0; j<TN; j++)
                {
                    sums[i][j] += avals[i] * bvals[j];
                }
            }

                
        }
        if((t+1) < N/BK)
        {
            sA[nxt][aCol + 0][aRow] = tmpA.x;
            sA[nxt][aCol + 1][aRow] = tmpA.y;
            sA[nxt][aCol + 2][aRow] = tmpA.z;
            sA[nxt][aCol + 3][aRow] = tmpA.w;

            sB[nxt][bRow + 0][bCol + 0] = tmpB0.x;
            sB[nxt][bRow + 0][bCol + 1] = tmpB0.y;
            sB[nxt][bRow + 0][bCol + 2] = tmpB0.z;
            sB[nxt][bRow + 0][bCol + 3] = tmpB0.w;

            sB[nxt][bRow + 4][bCol + 0] = tmpB1.x;
            sB[nxt][bRow + 4][bCol + 1] = tmpB1.y;
            sB[nxt][bRow + 4][bCol + 2] = tmpB1.z;
            sB[nxt][bRow + 4][bCol + 3] = tmpB1.w;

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
        gemm_2d<<<blocks, threads>>>(d_A, d_B, d_C, N);
    }

    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(start));

    for (int i=0; i<20; i++)
    {
        gemm_2d<<<blocks, threads>>>(d_A, d_B, d_C, N);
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