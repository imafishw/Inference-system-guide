#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
void check(cudaError_t code) {
    if (code != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(code));
        std::exit(1);
    }
}
constexpr int B = 256;
__global__ void partial(const float* x, float* sums, int n) {
    __shared__ float s[B];
    int lane = threadIdx.x;
    int i = blockIdx.x * B + lane;
    s[lane] = i < n ? x[i] : 0.0f;
    __syncthreads();
    for (int step=B/2; step>0; step/=2) {
        if (lane < step) s[lane] += s[lane + step];
        __syncthreads();
    }
    if (lane == 0) sums[blockIdx.x] = s[0];
}
int main() {
    for (int n : {1, 255, 256, 257, 1025}) {
        int blocks = (n+B-1)/B;
        std::vector<float> x(n), out(blocks);
        for(int i=0;i<n;++i) x[i]=float(i%7-3);
        float *dx=nullptr, *dy=nullptr;
        check(cudaMalloc(&dx, n*sizeof(float)));
        check(cudaMalloc(&dy, blocks*sizeof(float)));
        check(cudaMemcpy(dx, x.data(), n*sizeof(float), cudaMemcpyHostToDevice));
        partial<<<blocks,B>>>(dx,dy,n);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        check(cudaMemcpy(out.data(), dy, blocks*sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaFree(dy));
        check(cudaFree(dx));
        for(int b=0;b<blocks;++b) {
            float ref=0;
            for(int i=b*B;i<(b+1)*B && i<n;++i) ref+=x[i];
            if(out[b]!=ref) return 2;
        }
        std::printf("PASS n=%d blocks=%d\n",n,blocks);
    }
}
