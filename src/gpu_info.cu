#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        return 1; \
    } \
} while (0)

__global__ void d2dCopyKernel(const float4* __restrict__ src, float4* __restrict__ dst, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        dst[i] = src[i];
    }
}

int main() {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count == 0) {
        fprintf(stderr, "No CUDA devices found.\n");
        return 1;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    // Ampere (sm_86): 128 FP32 CUDA cores per SM, 2 FLOPs/cycle per core (FMA)
    int coresPerSM = 64;
    if (prop.major == 7) coresPerSM = 64;
    else if (prop.major == 8 && prop.minor == 0) coresPerSM = 64;
    else if (prop.major == 8 && prop.minor >= 6) coresPerSM = 128;
    else if (prop.major == 8 && prop.minor == 9) coresPerSM = 128;
    else if (prop.major == 9) coresPerSM = 128;

    int totalCores = prop.multiProcessorCount * coresPerSM;
    double clockGHz = prop.clockRate / 1e6; // kHz -> GHz
    double peakGFLOPs = static_cast<double>(totalCores) * clockGHz * 2.0;

    // Memory clockRate is in kHz; GDDR6 is DDR (2x)
    double memClockGHz = prop.memoryClockRate / 1e6;
    double peakBW_GBs = (memClockGHz * 2.0 * (prop.memoryBusWidth / 8.0));

    // Measure empirical VRAM bandwidth (128 MB copy)
    const size_t bytes = 128ULL * 1024ULL * 1024ULL;
    const size_t n4 = bytes / sizeof(float4);
    float4 *d_a = nullptr, *d_b = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMemset(d_a, 1, bytes));

    int block = 256;
    int grid = prop.multiProcessorCount * 32;
    d2dCopyKernel<<<grid, block>>>(d_a, d_b, n4);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < 20; ++i) {
        d2dCopyKernel<<<grid, block>>>(d_a, d_b, n4);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    double measuredBW_GBs = (2.0 * static_cast<double>(bytes) * 20.0) / (ms * 1e-3) / 1e9;

    printf("GPU_NAME=%s\n", prop.name);
    printf("COMPUTE_CAP=%d.%d\n", prop.major, prop.minor);
    printf("SM_COUNT=%d\n", prop.multiProcessorCount);
    printf("CORES_PER_SM=%d\n", coresPerSM);
    printf("CUDA_CORES=%d\n", totalCores);
    printf("GPU_CLOCK_GHZ=%.3f\n", clockGHz);
    printf("VRAM_MB=%zu\n", static_cast<size_t>(prop.totalGlobalMem / (1024ULL * 1024ULL)));
    printf("MEM_BUS_BITS=%d\n", prop.memoryBusWidth);
    printf("PEAK_FP32_GFLOPS=%.2f\n", peakGFLOPs);
    printf("THEORETICAL_BW_GBS=%.2f\n", peakBW_GBs);
    printf("MEASURED_BW_GBS=%.2f\n", measuredBW_GBs);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_a);
    cudaFree(d_b);
    return 0;
}
