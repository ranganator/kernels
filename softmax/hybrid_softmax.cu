#include <cuda_runtime.h>
#include <cooperative_groups.h>

#include <vector>
#include <algorithm>
#include <cstdlib>

namespace cg = cooperative_groups;

constexpr int THREADS = 256;

constexpr int MAX_BLOCKS = 1024;

__shared__ float warpMax[THREADS / 32];

__device__ float blockMax[MAX_BLOCKS];
__device__ float blockDenom[MAX_BLOCKS];

__device__ float globalMax;
__device__ float globalDenom;

__device__ __forceinline__ float warp_reduce(float maxi)
{

    for (int offset = 16; offset > 0; offset >>= 1)
    {
        maxi = fmaxf(__shfl_down_sync(0xffffffff, maxi, offset), maxi);
    }
    return maxi;
}

__device__ float block_reduce(float maxi)
{

    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;

    maxi = warp_reduce(maxi);
    if (lane == 0)
    {
        warpMax[warp] = maxi;
    }
    __syncthreads();

    if (warp == 0)
    {

        maxi = lane < THREADS / 32 ? warpMax[lane] : -INFINITY;

        maxi = warp_reduce(maxi);
    }

    return maxi;
}

__device__ __forceinline__ float warp_reduce_sum(float sum)
{

    for (int offset = 16; offset > 0; offset >>= 1)
    {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    return sum;
}

__device__ float block_reduce_sum(float sum)
{

    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;

    sum = warp_reduce_sum(sum);
    if (lane == 0)
    {
        warpMax[warp] = sum;
    }
    __syncthreads();

    if (warp == 0)
    {

        sum = lane < THREADS / 32 ? warpMax[lane] : 0.0f;

        sum = warp_reduce_sum(sum);
    }

    return sum;
}
__global__ void hybrid_softmax(float *input, float *output, int N)
{

    cg::grid_group grid = cg::this_grid();

    //  float maxi = -INFINITY;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    float total_d = 0;

    // #TODO should do a grid stride load cuz cooperative
    // for(int i = idx; i < N; i += gridDim.x*blockDim.x){
    //  }

    float val = idx < N ? input[idx] : -INFINITY;

    float maxi = val;

    maxi = block_reduce(maxi);

    __shared__ float sharedMax;

    if (threadIdx.x == 0)
    {
        sharedMax = maxi;
    }

    __syncthreads();

    val = idx < N ? __expf(val - sharedMax) : 0.0f;

    total_d = block_reduce_sum(val);

    if (threadIdx.x == 0)
    {

        blockMax[blockIdx.x] = maxi;
        blockDenom[blockIdx.x] = total_d;
    }

    grid.sync();

    if (blockIdx.x == 0)
    {

        float m = -INFINITY;

        for (int i = threadIdx.x; i < gridDim.x;
             i += blockDim.x)
        {

            m = fmaxf(m, blockMax[i]);
        }

        m = block_reduce(m);

        if (threadIdx.x == 0)
            globalMax = m;

        __syncthreads();

        float d = 0.0f;

        for (int i = threadIdx.x; i < gridDim.x;
             i += blockDim.x)
        {

            if (blockDenom[i] != 0.0f)
            {
                d += blockDenom[i] *
                     __expf(blockMax[i] - globalMax);
            }
        }

        d = block_reduce_sum(d);

        if (threadIdx.x == 0)
            globalDenom = d;
    }

    grid.sync();

    __shared__ float correction;

    if (threadIdx.x == 0)
    {
        correction = __expf(blockMax[blockIdx.x] - globalMax) / globalDenom;
    }

    __syncthreads();

    if (idx < N)
    {
        output[idx] = val * correction;
    }
}

int main()
{
    int device, numSMs, blocksPerSM;

    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, device);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, hybrid_softmax, THREADS, 0);

    int blocks = std::min(numSMs * blocksPerSM, MAX_BLOCKS);
    int N = blocks * THREADS;

    std::vector<float> input(N);

    for (int i = 0; i < N; i++)
    {
        input[i] = static_cast<float>(rand()) / RAND_MAX;
    }

    float *d_input, *d_output;

    cudaMalloc(&d_input, N * sizeof(float));
    cudaMalloc(&d_output, N * sizeof(float));

    cudaMemcpy(d_input, input.data(), N * sizeof(float), cudaMemcpyHostToDevice);

    void* args[] = {&d_input, &d_output, &N};

    cudaLaunchCooperativeKernel((void*)hybrid_softmax, dim3(blocks), dim3(THREADS), args, 0, nullptr);

    cudaDeviceSynchronize();

    cudaFree(d_input);
    cudaFree(d_output);

    return 0;
}