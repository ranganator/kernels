#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <math_constants.h>
#include <vector>
#include <algorithm>
#include <cstdlib>

namespace cg = cooperative_groups;

constexpr int THREADS = 256;
constexpr int MAX_BLOCKS = 1024;
constexpr int ITEMS = 16;

__device__ float blockMax[MAX_BLOCKS];
__device__ float blockDenom[MAX_BLOCKS];

__device__ float globalMax;
__device__ float globalDenom;

template <bool MAX>
__device__ __forceinline__ float warp_reduce(float val)
{
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        float other = __shfl_down_sync(0xffffffff, val, offset);
        val = MAX ? fmaxf(val, other) : val + other;
    }

    return val;
}

template <bool MAX>
__device__ __forceinline__ float block_reduce(float val, float* scratch)
{
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;

    val = warp_reduce<MAX>(val);

    if (lane == 0)
    {
        scratch[warp] = val;
    }

    __syncthreads();

    if (warp == 0)
    {
        val = lane < THREADS / 32 ? scratch[lane] : (MAX ? -CUDART_INF_F : 0.0f);
        val = warp_reduce<MAX>(val);
    }

    return val;
}

__global__ void hybrid_softmax(const float* input, float* output, int N)
{
    cg::grid_group grid = cg::this_grid();

    __shared__ float warpScratch[THREADS / 32];
    __shared__ float sharedMax;
    __shared__ float correction;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    float values[ITEMS];
    float maxi = -CUDART_INF_F;
    float total_d = 0.0f;



    #pragma unroll
    for (int j = 0; j < ITEMS; j++)
    {
        int i = idx + j * stride;

        values[j] = i < N ? input[i] : -CUDART_INF_F;
        maxi = fmaxf(maxi, values[j]);
    }

  

    maxi = block_reduce<true>(maxi, warpScratch);

    if (threadIdx.x == 0)
    {
        sharedMax = maxi;
    }

    __syncthreads();

   

    #pragma unroll
    for (int j = 0; j < ITEMS; j++)
    {
        int i = idx + j * stride;

        values[j] = i < N ? __expf(values[j] - sharedMax) : 0.0f;
        total_d += values[j];
    }


    total_d = block_reduce<false>(total_d, warpScratch);

    if (threadIdx.x == 0)
    {
        blockMax[blockIdx.x] = maxi;
        blockDenom[blockIdx.x] = total_d;
    }

    grid.sync();

 

    if (blockIdx.x == 0)
    {
        float m = -CUDART_INF_F;

        for (int i = threadIdx.x; i < gridDim.x; i += blockDim.x)
        {
            m = fmaxf(m, blockMax[i]);
        }

        m = block_reduce<true>(m, warpScratch);

        if (threadIdx.x == 0)
        {
            globalMax = m;
        }

        __syncthreads();

        float d = 0.0f;

        for (int i = threadIdx.x; i < gridDim.x; i += blockDim.x)
        {
            if (blockDenom[i] != 0.0f)
            {
                d += blockDenom[i] * __expf(blockMax[i] - globalMax);
            }
        }

        d = block_reduce<false>(d, warpScratch);

        if (threadIdx.x == 0)
        {
            globalDenom = d;
        }
    }

    grid.sync();

 

    if (threadIdx.x == 0)
    {
        correction = __expf(blockMax[blockIdx.x] - globalMax) / globalDenom;
    }

    __syncthreads();



    #pragma unroll
    for (int j = 0; j < ITEMS; j++)
    {
        int i = idx + j * stride;

        if (i < N)
        {
            output[i] = values[j] * correction;
        }
    }
}

int main()
{
    int device, numSMs, blocksPerSM;

    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, device);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, hybrid_softmax, THREADS, 0);

    int N = 500000;

    int maxBlocks = std::min(numSMs * blocksPerSM, MAX_BLOCKS);
    int blocks = (N + THREADS * ITEMS - 1) / (THREADS * ITEMS);

    if (blocks > maxBlocks)
        return 1;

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