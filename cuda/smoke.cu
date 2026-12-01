#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

__global__ void write_answer(int* result) {
    *result = 42;
}

int main() {
    int* device;
    int result = 0;
    check(cudaMalloc(&device, sizeof(result)));
    write_answer<<<1, 1>>>(device);
    check(cudaGetLastError());
    check(cudaMemcpy(&result, device, sizeof(result), cudaMemcpyDeviceToHost));
    check(cudaFree(device));
    std::printf("CUDA kernel returned %d (expected 42)\n", result);
    return result == 42 ? 0 : 1;
}
