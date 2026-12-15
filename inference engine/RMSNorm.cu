#include <cuda_runtime.h>
#include <cooperative_groups.h>


namespace cg = cooperative_groups;

constexpr int ELEMENTS_PER_THREAD = 4;

constexpr int THREADS = 1024;

__device__ __forceinline__ float warp_reduce(float sum){

    for(int offset  = 16; offset >0; offset >>=1 ){

         sum += __shfl_down_sync(0xffffffff, sum, offset);
    }

    return sum;
}

__device__ __forceinline__ float block_reduce(float sum){

int warp = threadIdx.x/32;

int lane = threadIdx.x % 32;

__shared__ float  warp_sums[THREADS/32];

sum = warp_reduce(sum);

if(lane == 0){
    warp_sums[warp] = sum;
}
   __syncthreads();

    if (warp == 0) {
        sum = lane < THREADS / 32
            ? warp_sums[lane] : 0.0f;

        sum = warp_reduce(sum); 
    }

    return sum;


}

__global__ void rmsnorm_cooperative(const float* x, const float* weight, float* global_sum, float* output, int n, float eps) {

    cg::grid_group grid = cg::this_grid();

    int idx = blockIdx.x * blockDim.x * ELEMENTS_PER_THREAD + threadIdx.x;

    float values[ELEMENTS_PER_THREAD];
    float sum = 0.0f;

     #pragma unroll
     for (int i = 0; i < ELEMENTS_PER_THREAD; i++) {
         int j = idx + i * blockDim.x;

         values[i] = j < n ? x[j] : 0.0f;
         sum = fmaf(values[i], values[i], sum);
     }

     sum = block_reduce(sum);

     if (threadIdx.x == 0)
         atomicAdd(global_sum, sum);

     grid.sync();

     float inv_rms = rsqrtf(*global_sum / n + eps);

     #pragma unroll
     for (int i = 0; i < ELEMENTS_PER_THREAD; i++) {
         int j = idx + i * blockDim.x;

         if (j < n)
             output[j] = values[i] * inv_rms * weight[j];
     }
}