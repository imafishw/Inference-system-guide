#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <algorithm>
#include "student.cuh"

void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void test(int M, int N, int K) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> value(-1,1);
    std::vector<float> a(M*K), b(K*N), c(M*N);
    for (auto& v : a) v=value(rng);
    for (auto& v : b) v=value(rng);
    float *A, *B, *C;
    check(cudaMalloc(&A,a.size()*sizeof(float)));
    check(cudaMalloc(&B,b.size()*sizeof(float)));
    check(cudaMalloc(&C,c.size()*sizeof(float)));
    check(cudaMemcpy(A,a.data(),a.size()*sizeof(float),cudaMemcpyHostToDevice));
    check(cudaMemcpy(B,b.data(),b.size()*sizeof(float),cudaMemcpyHostToDevice));
    check(cudaMemset(C,0xff,c.size()*sizeof(float))); // NaN reveals missing writes
    dim3 block(16,16), grid((N+15)/16,(M+15)/16);
    gemm<<<grid,block>>>(A,B,C,M,N,K);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(c.data(),C,c.size()*sizeof(float),cudaMemcpyDeviceToHost));
    check(cudaFree(A)); check(cudaFree(B)); check(cudaFree(C));
    double worst=0;
    for(int i=0;i<M;++i) for(int j=0;j<N;++j) {
        double ref=0;
        for(int k=0;k<K;++k) ref+=double(a[i*K+k])*b[k*N+j];
        double got=c[i*N+j], err=std::abs(got-ref);
        if(!std::isfinite(got) || err>1e-4+1e-4*std::abs(ref)) {
            std::fprintf(stderr,"FAIL (%d,%d) got %g expected %g\n",i,j,got,ref);
            std::exit(2);
        }
        worst=std::max(worst,err);
    }
    std::printf("PASS M=%d N=%d K=%d max_abs=%g\n",M,N,K,worst);
}
int main() {
    test(1,1,1);
    test(3,7,5);
    test(16,16,16);
    test(17,33,19);
    test(127,65,257);
}
