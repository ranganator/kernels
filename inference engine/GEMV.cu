#include <cuda_runtime.h>

__global__ void GEMV(const float* X, const float* v, const float* y,  int M, int K, int N){

// basically M x K * K x 1
// put


}