#include <cuda_runtime.h>

// X*v = y;
__global__ void GEMV(const float* X, const float* v, float* y,  int M, int K){

// basically M x K * K x 1
// we are gonna use 1 warp to traverse through 1 row

int warps_per_block = blockDim.x/ 32;

int warpId = threadIdx.x/32;

int lane  = threadIdx.x%32;

int row = blockIdx.x*warps_per_block + warpId;

float sum = 0.0f;

extern __shared__ float v_shared[];

int idx = blockDim.x*blockIdx.x + threadIdx.x;

for(int i = threadIdx.x; i< K ; i+= blockDim.x){ // traverse through blockDim, cuz shared memory is private to a block

   

        v_shared[i] = v[i];


}

__syncthreads();

if(row >= M) return;

for(int i = lane; i < K ; i+= 32){

    sum += X[row*K +  i] * v_shared[i];
}

// since each warp traverses through a row, we warp shuffle to get the elemeent from each warp

for(int offset = 16; offset > 0; offset >>=1){
    sum += __shfl_down_sync(0xffffffff, sum, offset);
}

if(lane == 0){
y[row] = sum;

}
}