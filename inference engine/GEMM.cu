#include <cuda_runtime.h>



constexpr int BM = 64;

constexpr int BK = 8;

constexpr int BN = 64;

constexpr int TM = 4;

constexpr int TN = 4;


__global__ void matmul(const float* A, const float* B, float* C, int M, int N, int K){


int blockRow = blockIdx.y*BM;

int blockCol = blockIdx.x*BN;

int NUM_THREADS = BM/TM * BN/TN;

int tid = threadIdx.y * blockDim.x + threadIdx.x;

float acc[TM][TN] = {0.0f};

float Areg[TM];

float Breg[TN];

int threadRow = threadIdx.y * TM;

int threadCol = threadIdx.x * TN;

__shared__ float sA[BM][BK];

__shared__ float sB[BK][BN];

for(int k0 = 0; k0 < K; k0 += BK){

for(int idx = tid; idx < BM*BK ; idx += NUM_THREADS ){

    int Arow = idx/BK;  // cant use ty and tx cuz num of threads != num of elements
    
    int Acol = idx % BK;

    int globalArow = blockRow + Arow;

    int globalAcol = k0 + Acol;

    if(globalArow < M && globalAcol < K){

      sA[Arow][Acol] = A[globalArow*K + globalAcol];        
    }else{

        sA[Arow][Acol] = 0.0f;
    }

}

for(int idx = tid; idx < BK*BN ; idx += NUM_THREADS ){

    int Brow = idx/BN;  // cant use ty and tx cuz num of threads != num of elements
    
    int Bcol = idx % BN;

    int globalBrow = k0 + Brow;

    int globalBcol = blockCol + Bcol;

    if(globalBrow < K && globalBcol < N){

      sB[Brow][Bcol] = B[globalBrow*N + globalBcol];        
    }else{

        sB[Brow][Bcol] = 0.0f;
    }

}

__syncthreads();




for(int k=0; k <BK; k++){

    for(int i = 0; i < TM; i++){
      
    Areg[i] = sA[threadRow + i][k];

    }

     for(int j = 0; j < TN; j++){

        Breg[j] = sB[k][threadCol +j];
    }


    for(int i =0 ; i<TM;i++){
        for(int j =0; j<TN;j++){

            acc[i][j] += Areg[i]*Breg[j];
        }
    }
}

__syncthreads();


}

int globalCrow = blockRow + threadRow;

int globalCcol = blockCol + threadCol;

for(int i = 0; i < TM;i++){
    for(int j = 0; j < TN; j++){
       
         if(globalCrow+ i < M && globalCcol + j < N){
        C[(globalCrow + i)* N + (globalCcol + j)] = acc[i][j];
         }
    }
}



}


