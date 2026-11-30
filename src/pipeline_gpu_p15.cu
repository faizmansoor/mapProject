#include "common.h"

#include <cuda_runtime.h>
#include <chrono>
#include <cstring>

#define MAX_K 31
#define MAX_R 15

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        std::exit(1); \
    } \
} while (0)

__constant__ float c_gauss[MAX_K];

__device__ __forceinline__ int d_clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ uint8_t d_clamp_u8_round(float v) {
    int iv = __float2int_rn(v);
    if (iv < 0) return 0;
    if (iv > 255) return 255;
    return static_cast<uint8_t>(iv);
}

// Shared-memory tiled 1D horizontal Gaussian pass: uint8 -> float
// Block: (32, 8)
__global__ void gaussHorizKernel(const uint8_t* __restrict__ src,
                                 float* __restrict__ temp,
                                 int w,
                                 int h,
                                 int r) {
    __shared__ float tile[8][32 + 2 * MAX_R];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int gx0 = blockIdx.x * 32;
    const int gy = blockIdx.y * 8 + ty;

    if (gy < h) {
        const uint8_t* srow = src + static_cast<size_t>(gy) * w;
        const int tileW = 32 + 2 * r;
        for (int lx = tx; lx < tileW; lx += 32) {
            int sx = d_clampi(gx0 - r + lx, 0, w - 1);
            tile[ty][lx] = static_cast<float>(srow[sx]);
        }
    }
    __syncthreads();

    const int gx = gx0 + tx;
    if (gx < w && gy < h) {
        float sum = 0.0f;
        const int base = tx + r;
        #pragma unroll
        for (int i = -MAX_R; i <= MAX_R; ++i) {
            if (i >= -r && i <= r) {
                sum += tile[ty][base + i] * c_gauss[i + r];
            }
        }
        temp[static_cast<size_t>(gy) * w + gx] = sum;
    }
}

// Shared-memory tiled 1D vertical Gaussian pass: float -> uint8
// Note: supports local vertical slice [yOffset, yOffset + sliceH) inside a full image of height h
// Block: (32, 8)
__global__ void gaussVertKernel(const float* __restrict__ temp,
                                uint8_t* __restrict__ blur,
                                int w,
                                int h,
                                int r,
                                int yStart,
                                int yEnd) {
    __shared__ float tile[8 + 2 * MAX_R][32];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int gx = blockIdx.x * 32 + tx;
    const int gy0 = yStart + blockIdx.y * 8;
    const int tileH = 8 + 2 * r;

    if (gx < w) {
        for (int ly = ty; ly < tileH; ly += 8) {
            int sy = d_clampi(gy0 - r + ly, 0, h - 1);
            tile[ly][tx] = temp[static_cast<size_t>(sy) * w + gx];
        }
    }
    __syncthreads();

    const int gy = gy0 + ty;
    if (gx < w && gy < yEnd) {
        float sum = 0.0f;
        const int base = ty + r;
        for (int i = -r; i <= r; ++i) {
            sum += tile[base + i][tx] * c_gauss[i + r];
        }
        blur[static_cast<size_t>(gy) * w + gx] = d_clamp_u8_round(sum);
    }
}

// Shared-memory tiled 3x3 Sobel magnitude: uint8 -> uint8
// Block: (32, 8)
__global__ void sobelKernel(const uint8_t* __restrict__ blur,
                            uint8_t* __restrict__ sobel,
                            int w,
                            int h,
                            int yStart,
                            int yEnd) {
    __shared__ uint8_t tile[10][34];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int gx0 = blockIdx.x * 32;
    const int gy0 = yStart + blockIdx.y * 8;

    // Cooperative load of 34x10 tile using 256 threads (32x8)
    const int tid = ty * 32 + tx;
    for (int idx = tid; idx < 34 * 10; idx += 256) {
        int ly = idx / 34;
        int lx = idx % 34;
        int sx = d_clampi(gx0 - 1 + lx, 0, w - 1);
        int sy = d_clampi(gy0 - 1 + ly, 0, h - 1);
        tile[ly][lx] = blur[static_cast<size_t>(sy) * w + sx];
    }
    __syncthreads();

    const int gx = gx0 + tx;
    const int gy = gy0 + ty;
    if (gx < w && gy < yEnd) {
        int p00 = tile[ty][tx],     p01 = tile[ty][tx + 1],     p02 = tile[ty][tx + 2];
        int p10 = tile[ty + 1][tx],                             p12 = tile[ty + 1][tx + 2];
        int p20 = tile[ty + 2][tx], p21 = tile[ty + 2][tx + 1], p22 = tile[ty + 2][tx + 2];

        int dx = -p00 + p02 - 2 * p10 + 2 * p12 - p20 + p22;
        int dy = -p00 - 2 * p01 - p02 + p20 + 2 * p21 + p22;
        float mag = sqrtf(static_cast<float>(dx * dx + dy * dy));
        sobel[static_cast<size_t>(gy) * w + gx] = d_clamp_u8_round(mag);
    }
}

__global__ void thresholdKernel(const uint8_t* __restrict__ sobel,
                                uint8_t* __restrict__ dst,
                                size_t offset,
                                size_t count,
                                uint8_t threshold) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        uint8_t v = sobel[offset + idx];
        dst[offset + idx] = (v >= threshold) ? 255 : 0;
    }
}

static void printUsage(const char* prog) {
    std::cerr << "Usage: " << prog << " <input.pgm> [--mode staged|resident|streams] "
              << "[--kernel 7] [--sigma 1.0] [--thresh 128] [--streams 4] "
              << "[--runs 10] [--warmup 1] [--verify] [--out output.pgm]\n";
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printUsage(argv[0]);
        return 1;
    }

    std::string inputPath = argv[1];
    std::string mode = "resident";
    int k = 7;
    float sigma = 1.0f;
    uint8_t threshold = 128;
    int numStreams = 4;
    int runs = 10;
    int warmup = 1;
    bool verify = false;
    std::string outPath;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (arg == "--kernel" && i + 1 < argc) k = std::atoi(argv[++i]);
        else if (arg == "--sigma" && i + 1 < argc) sigma = static_cast<float>(std::atof(argv[++i]));
        else if (arg == "--thresh" && i + 1 < argc) threshold = static_cast<uint8_t>(std::atoi(argv[++i]));
        else if (arg == "--streams" && i + 1 < argc) numStreams = std::atoi(argv[++i]);
        else if (arg == "--runs" && i + 1 < argc) runs = std::atoi(argv[++i]);
        else if (arg == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if (arg == "--verify") verify = true;
        else if (arg == "--out" && i + 1 < argc) outPath = argv[++i];
        else {
            printUsage(argv[0]);
            return 1;
        }
    }

    if (k > MAX_K) {
        std::cerr << "Error: max supported kernel size is " << MAX_K << "\n";
        return 1;
    }

    try {
        Image src = readPGM(inputPath);
        const int w = src.w;
        const int h = src.h;
        const int r = k / 2;
        const size_t n = static_cast<size_t>(w) * h;
        const std::vector<float> g = makeGaussian1D(k, sigma);
        CUDA_CHECK(cudaMemcpyToSymbol(c_gauss, g.data(), static_cast<size_t>(k) * sizeof(float)));

        // Pinned host buffers for realistic fast PCIe transfers (and required for async streams)
        uint8_t *h_src = nullptr, *h_dst = nullptr, *h_stage = nullptr;
        CUDA_CHECK(cudaMallocHost(&h_src, n));
        CUDA_CHECK(cudaMallocHost(&h_dst, n));
        CUDA_CHECK(cudaMallocHost(&h_stage, n));
        std::memcpy(h_src, src.data.data(), n);

        uint8_t *d_src = nullptr, *d_blur = nullptr, *d_sobel = nullptr, *d_dst = nullptr;
        float* d_temp = nullptr;
        CUDA_CHECK(cudaMalloc(&d_src, n));
        CUDA_CHECK(cudaMalloc(&d_temp, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_blur, n));
        CUDA_CHECK(cudaMalloc(&d_sobel, n));
        CUDA_CHECK(cudaMalloc(&d_dst, n));

        dim3 block(32, 8);
        dim3 gridFull((w + 31) / 32, (h + 7) / 8);
        int tThreads = 256;
        int tBlocks = static_cast<int>((n + tThreads - 1) / tThreads);

        std::vector<cudaStream_t> streams(numStreams);
        for (int s = 0; s < numStreams; ++s) CUDA_CHECK(cudaStreamCreate(&streams[s]));

        // Pre-allocate per-stream scratch buffers for race-free streams mode
        const int halo = r + 1;
        const int numChunks = (h >= numStreams * 16) ? (numStreams * 2) : 1;
        const int chunkRows = (h + numChunks - 1) / numChunks;
        const size_t maxInH = static_cast<size_t>(chunkRows + 2 * halo);
        const size_t sBytes = maxInH * w;
        std::vector<uint8_t*> vs_src(numStreams, nullptr), vs_blur(numStreams, nullptr),
                              vs_sobel(numStreams, nullptr), vs_dst(numStreams, nullptr);
        std::vector<float*> vs_temp(numStreams, nullptr);
        if (mode == "streams") {
            for (int s = 0; s < numStreams; ++s) {
                CUDA_CHECK(cudaMalloc(&vs_src[s], sBytes));
                CUDA_CHECK(cudaMalloc(&vs_temp[s], sBytes * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&vs_blur[s], sBytes));
                CUDA_CHECK(cudaMalloc(&vs_sobel[s], sBytes));
                CUDA_CHECK(cudaMalloc(&vs_dst[s], sBytes));
            }
        }

        cudaEvent_t evStart, evStop, evK0, evK1, evT0, evT1;
        CUDA_CHECK(cudaEventCreate(&evStart));
        CUDA_CHECK(cudaEventCreate(&evStop));
        CUDA_CHECK(cudaEventCreate(&evK0));
        CUDA_CHECK(cudaEventCreate(&evK1));
        CUDA_CHECK(cudaEventCreate(&evT0));
        CUDA_CHECK(cudaEventCreate(&evT1));

        int verifyErr = 0;
        const double mp = static_cast<double>(n) / 1e6;

        for (int iter = 0; iter < warmup + runs; ++iter) {
            float totalMs = 0.0f, kernelMs = 0.0f, transferMs = 0.0f;

            if (mode == "staged") {
                // Stage 1: Gaussian (H2D src -> horiz -> vert -> D2H blur)
                // Stage 2: Sobel    (H2D blur -> sobel -> D2H sobel)
                // Stage 3: Thresh   (H2D sobel -> thresh -> D2H dst)
                auto c0 = std::chrono::high_resolution_clock::now();

                float dt = 0.0f;
                // H2D 1
                CUDA_CHECK(cudaEventRecord(evT0));
                CUDA_CHECK(cudaMemcpy(d_src, h_src, n, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaEventRecord(evT1));
                CUDA_CHECK(cudaEventSynchronize(evT1));
                CUDA_CHECK(cudaEventElapsedTime(&dt, evT0, evT1));
                transferMs += dt;

                // Kernel 1 (Gaussian H+V)
                CUDA_CHECK(cudaEventRecord(evK0));
                gaussHorizKernel<<<gridFull, block>>>(d_src, d_temp, w, h, r);
                gaussVertKernel<<<gridFull, block>>>(d_temp, d_blur, w, h, r, 0, h);
                CUDA_CHECK(cudaEventRecord(evK1));
                CUDA_CHECK(cudaEventSynchronize(evK1));
                CUDA_CHECK(cudaEventElapsedTime(&dt, evK0, evK1));
                kernelMs += dt;

                // D2H 1 + H2D 2
                CUDA_CHECK(cudaEventRecord(evT0));
                CUDA_CHECK(cudaMemcpy(h_stage, d_blur, n, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(d_blur, h_stage, n, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaEventRecord(evT1));
                CUDA_CHECK(cudaEventSynchronize(evT1));
                CUDA_CHECK(cudaEventElapsedTime(&dt, evT0, evT1));
                transferMs += dt;

                // Kernel 2 (Sobel)
                CUDA_CHECK(cudaEventRecord(evK0));
                sobelKernel<<<gridFull, block>>>(d_blur, d_sobel, w, h, 0, h);
                CUDA_CHECK(cudaEventRecord(evK1));
                CUDA_CHECK(cudaEventSynchronize(evK1));
                CUDA_CHECK(cudaEventElapsedTime(&dt, evK0, evK1));
                kernelMs += dt;

                // D2H 2 + H2D 3
                CUDA_CHECK(cudaEventRecord(evT0));
                CUDA_CHECK(cudaMemcpy(h_stage, d_sobel, n, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(d_sobel, h_stage, n, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaEventRecord(evT1));
                CUDA_CHECK(cudaEventSynchronize(evT1));
                CUDA_CHECK(cudaEventElapsedTime(&dt, evT0, evT1));
                transferMs += dt;

                // Kernel 3 (Threshold)
                CUDA_CHECK(cudaEventRecord(evK0));
                thresholdKernel<<<tBlocks, tThreads>>>(d_sobel, d_dst, 0, n, threshold);
                CUDA_CHECK(cudaEventRecord(evK1));
                CUDA_CHECK(cudaEventSynchronize(evK1));
                CUDA_CHECK(cudaEventElapsedTime(&dt, evK0, evK1));
                kernelMs += dt;

                // D2H 3
                CUDA_CHECK(cudaEventRecord(evT0));
                CUDA_CHECK(cudaMemcpy(h_dst, d_dst, n, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaEventRecord(evT1));
                CUDA_CHECK(cudaEventSynchronize(evT1));
                CUDA_CHECK(cudaEventElapsedTime(&dt, evT0, evT1));
                transferMs += dt;

                auto c1 = std::chrono::high_resolution_clock::now();
                totalMs = static_cast<float>(std::chrono::duration<double, std::milli>(c1 - c0).count());
            } else if (mode == "resident") {
                // Single H2D -> all kernels on device -> single D2H
                CUDA_CHECK(cudaEventRecord(evStart));
                CUDA_CHECK(cudaMemcpy(d_src, h_src, n, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaEventRecord(evK0));
                gaussHorizKernel<<<gridFull, block>>>(d_src, d_temp, w, h, r);
                gaussVertKernel<<<gridFull, block>>>(d_temp, d_blur, w, h, r, 0, h);
                sobelKernel<<<gridFull, block>>>(d_blur, d_sobel, w, h, 0, h);
                thresholdKernel<<<tBlocks, tThreads>>>(d_sobel, d_dst, 0, n, threshold);
                CUDA_CHECK(cudaEventRecord(evK1));
                CUDA_CHECK(cudaMemcpy(h_dst, d_dst, n, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaEventRecord(evStop));
                CUDA_CHECK(cudaEventSynchronize(evStop));

                CUDA_CHECK(cudaEventElapsedTime(&totalMs, evStart, evStop));
                CUDA_CHECK(cudaEventElapsedTime(&kernelMs, evK0, evK1));
                transferMs = std::max(0.0f, totalMs - kernelMs);
            } else if (mode == "streams") {
                // Race-free chunked horizontal strips overlapped across N CUDA streams.
                CUDA_CHECK(cudaEventRecord(evStart));
                for (int c = 0; c < numChunks; ++c) {
                    int s = c % numStreams;
                    int y0 = c * chunkRows;
                    if (y0 >= h) break;
                    int y1 = std::min(h, y0 + chunkRows);
                    int outH = y1 - y0;

                    int inY0 = std::max(0, y0 - halo);
                    int inY1 = std::min(h, y1 + halo);
                    int inH = inY1 - inY0;
                    int offY = y0 - inY0;
                    size_t inOff = static_cast<size_t>(inY0) * w;
                    size_t inBytes = static_cast<size_t>(inH) * w;

                    CUDA_CHECK(cudaMemcpyAsync(vs_src[s], h_src + inOff, inBytes,
                                               cudaMemcpyHostToDevice, streams[s]));

                    dim3 gH((w + 31) / 32, (inH + 7) / 8);
                    gaussHorizKernel<<<gH, block, 0, streams[s]>>>(
                        vs_src[s], vs_temp[s], w, inH, r);

                    int vY0 = std::max(0, offY - 1);
                    int vY1 = std::min(inH, offY + outH + 1);
                    dim3 gV((w + 31) / 32, ((vY1 - vY0) + 7) / 8);
                    gaussVertKernel<<<gV, block, 0, streams[s]>>>(
                        vs_temp[s], vs_blur[s], w, inH, r, vY0, vY1);

                    dim3 gS((w + 31) / 32, (outH + 7) / 8);
                    sobelKernel<<<gS, block, 0, streams[s]>>>(
                        vs_blur[s], vs_sobel[s], w, inH, offY, offY + outH);

                    size_t localOutOff = static_cast<size_t>(offY) * w;
                    size_t outCount = static_cast<size_t>(outH) * w;
                    int tb = static_cast<int>((outCount + tThreads - 1) / tThreads);
                    thresholdKernel<<<tb, tThreads, 0, streams[s]>>>(
                        vs_sobel[s], vs_dst[s], localOutOff, outCount, threshold);

                    size_t globalOutOff = static_cast<size_t>(y0) * w;
                    CUDA_CHECK(cudaMemcpyAsync(h_dst + globalOutOff, vs_dst[s] + localOutOff, outCount,
                                               cudaMemcpyDeviceToHost, streams[s]));
                }
                CUDA_CHECK(cudaEventRecord(evStop));
                CUDA_CHECK(cudaEventSynchronize(evStop));
                CUDA_CHECK(cudaEventElapsedTime(&totalMs, evStart, evStop));
                kernelMs = totalMs;
                transferMs = 0.0f;
            } else {
                throw std::runtime_error("Unknown GPU mode: " + mode);
            }

            if (iter == 0 && verify) {
                Image dstImg{w, h, std::vector<uint8_t>(h_dst, h_dst + n)};
                Image refDst;
                runSequentialPipelineRef(src, refDst, k, sigma, threshold);
                verifyErr = maxAbsDiff(dstImg, refDst);
                double mismatch = mismatchRate(dstImg, refDst) * 100.0;
                std::cerr << "VERIFY gpu_p15_" << mode << ": final_max_diff=" << verifyErr
                          << ", thresh_mismatch_pct=" << std::fixed << std::setprecision(4) << mismatch << "%\n";
            }

            if (iter >= warmup) {
                double mps = mp / (totalMs / 1000.0);
                std::cout << "RUN," << (iter - warmup + 1) << ","
                          << std::fixed << std::setprecision(4)
                          << totalMs << "," << kernelMs << "," << transferMs << ","
                          << mps << "," << verifyErr << "\n";
            }
        }

        if (!outPath.empty()) {
            Image outImg{w, h, std::vector<uint8_t>(h_dst, h_dst + n)};
            writePGM(outPath, outImg);
        }

        if (mode == "streams") {
            for (int s = 0; s < numStreams; ++s) {
                CUDA_CHECK(cudaFree(vs_src[s]));
                CUDA_CHECK(cudaFree(vs_temp[s]));
                CUDA_CHECK(cudaFree(vs_blur[s]));
                CUDA_CHECK(cudaFree(vs_sobel[s]));
                CUDA_CHECK(cudaFree(vs_dst[s]));
            }
        }
        for (int s = 0; s < numStreams; ++s) CUDA_CHECK(cudaStreamDestroy(streams[s]));
        CUDA_CHECK(cudaEventDestroy(evStart));
        CUDA_CHECK(cudaEventDestroy(evStop));
        CUDA_CHECK(cudaEventDestroy(evK0));
        CUDA_CHECK(cudaEventDestroy(evK1));
        CUDA_CHECK(cudaEventDestroy(evT0));
        CUDA_CHECK(cudaEventDestroy(evT1));
        CUDA_CHECK(cudaFree(d_src));
        CUDA_CHECK(cudaFree(d_temp));
        CUDA_CHECK(cudaFree(d_blur));
        CUDA_CHECK(cudaFree(d_sobel));
        CUDA_CHECK(cudaFree(d_dst));
        CUDA_CHECK(cudaFreeHost(h_src));
        CUDA_CHECK(cudaFreeHost(h_dst));
        CUDA_CHECK(cudaFreeHost(h_stage));
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
