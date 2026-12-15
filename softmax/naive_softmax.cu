#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include <algorithm>

constexpr int THREADS = 256;

constexpr int N = 1000000;

namespace cg = cooperative_groups;

constexpr int NUM_BLOCKS = (N + THREADS -1)/ THREADS;

__device__ float blockMax[NUM_BLOCKS];
__device__ float blockSum[NUM_BLOCKS];


__device__ __forceinline__ float warp_reduce(float maxi){

    for(int offset = 16; offset > 0; offset >>=1){

        maxi = fmaxf(__shfl_down_sync(0xffffffff, maxi, offset), maxi);
    }

    return maxi;
}


__device__ __forceinline__ float warp_reduce_sum(float sum){

    for(int offset = 16; offset > 0; offset >>=1){

        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }

    return sum;
}




__global__ void naive_softmax(float* input, float* output, int N){

    cg::grid_group grid = cg::this_grid();

    __shared__ float warpMax[THREADS/32];
    __shared__ float warpSum[THREADS/32];

    int idx = blockDim.x*blockIdx.x + threadIdx.x;

    int warp = threadIdx.x/32;

    int lane = threadIdx.x % 32;

    // PASS 1: Find global maximum

    float maxi = -INFINITY;

    for(int i = idx; i < N; i += blockDim.x*gridDim.x){

        maxi = fmaxf(maxi, input[i]);
    }

    maxi = warp_reduce(maxi);

    if(lane == 0){

        warpMax[warp] = maxi;
    }

    __syncthreads();

    if(warp == 0){

        maxi = lane < THREADS/32 ? warpMax[lane] : -INFINITY;

        maxi = warp_reduce(maxi);
    }

    if(threadIdx.x == 0){

        blockMax[blockIdx.x] = maxi;
    }

    grid.sync();


    if(blockIdx.x == 0){

        maxi = -INFINITY;

        for(int i = threadIdx.x; i < gridDim.x; i += blockDim.x){

            maxi = fmaxf(maxi, blockMax[i]);
        }

        maxi = warp_reduce(maxi);

        if(lane == 0){

            warpMax[warp] = maxi;
        }

        __syncthreads();

        if(warp == 0){

            maxi = lane < THREADS/32 ? warpMax[lane] : -INFINITY;

            maxi = warp_reduce(maxi);

            if(lane == 0){

                blockMax[0] = maxi;
            }
        }
    }

    grid.sync();

    float globalMax = blockMax[0];



   

    float sum = 0.0f;

    for(int i = idx; i < N; i += blockDim.x*gridDim.x){

        float val = expf(input[i] - globalMax);

        output[i] = val;

        sum += val;
    }

    sum = warp_reduce_sum(sum);

    if(lane == 0){

        warpSum[warp] = sum;
    }

    __syncthreads();

    if(warp == 0){

        sum = lane < THREADS/32 ? warpSum[lane] : 0.0f;

        sum = warp_reduce_sum(sum);
    }

    if(threadIdx.x == 0){

        blockSum[blockIdx.x] = sum;
    }

    grid.sync();


    if(blockIdx.x == 0){

        sum = 0.0f;

        for(int i = threadIdx.x; i < gridDim.x; i += blockDim.x){

            sum += blockSum[i];
        }

        sum = warp_reduce_sum(sum);

        if(lane == 0){

            warpSum[warp] = sum;
        }

        __syncthreads();

        if(warp == 0){

            sum = lane < THREADS/32 ? warpSum[lane] : 0.0f;

            sum = warp_reduce_sum(sum);

            if(lane == 0){

                blockSum[0] = sum;
            }
        }
    }

    grid.sync();

    float globalSum = blockSum[0];




    float invSum = 1.0f/globalSum;

    for(int i = idx; i < N; i += blockDim.x*gridDim.x){

        output[i] *= invSum;
    }

}





#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t err = (call);                             \
        if(err != cudaSuccess){                               \
            printf("%s\n", cudaGetErrorString(err));           \
            return 1;                                         \
        }                                                     \
    } while(0)


int main(){

    int n = N;

    std::vector<float> input(N);
    std::vector<float> output(N);

    for(int i = 0; i < N; i++){

        input[i] = (i % 100)/10.0f;
    }

    float* d_input;
    float* d_output;

    CUDA_CHECK(cudaMalloc(&d_input, N*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, N*sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_input, input.data(),
                         N*sizeof(float), cudaMemcpyHostToDevice));



    int device;
    CUDA_CHECK(cudaGetDevice(&device));

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    if(!prop.cooperativeLaunch){

        printf("Cooperative launch not supported\n");

        return 1;
    }

    int blocksPerSM;

    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocksPerSM,
        naive_softmax,
        THREADS,
        0
    ));

    int blocks = std::min(NUM_BLOCKS,
                          blocksPerSM*prop.multiProcessorCount);

    printf("SM count: %d\n", prop.multiProcessorCount);
    printf("Blocks per SM: %d\n", blocksPerSM);
    printf("Total blocks: %d\n", blocks);


    void* args[] = {

        &d_input,
        &d_output,
        &n
    };


  

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

   

    CUDA_CHECK(cudaLaunchCooperativeKernel(
        (void*)naive_softmax,
        dim3(blocks),
        dim3(THREADS),
        args,
        0,
        0
    ));

    CUDA_CHECK(cudaDeviceSynchronize());


    CUDA_CHECK(cudaEventRecord(start));

    for(int i = 0; i < 100; i++){

        CUDA_CHECK(cudaLaunchCooperativeKernel(
            (void*)naive_softmax,
            dim3(blocks),
            dim3(THREADS),
            args,
            0,
            0
        ));
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms;

    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    printf("Average execution time: %f ms\n", ms/100.0f);




    CUDA_CHECK(cudaMemcpy(output.data(), d_output,
                         N*sizeof(float), cudaMemcpyDeviceToHost));



    double total = 0.0;

    for(int i = 0; i < N; i++){

        total += output[i];
    }



    float globalMax;
    float globalSum;

    CUDA_CHECK(cudaMemcpyFromSymbol(&globalMax, blockMax, sizeof(float)));
    CUDA_CHECK(cudaMemcpyFromSymbol(&globalSum, blockSum, sizeof(float)));


    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(d_input);
    cudaFree(d_output);

    return 0;
}