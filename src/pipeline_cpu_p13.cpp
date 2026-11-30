#include "common.h"

#include <chrono>
#include <immintrin.h>
#include <omp.h>

static void printUsage(const char* prog) {
    std::cerr << "Usage: " << prog << " <input.pgm> [--kernel 7] [--sigma 1.0] [--thresh 128] "
              << "[--threads N] [--runs 10] [--warmup 1] [--verify] [--out output.pgm]\n";
}

// Best CPU (P13-style): OpenMP static scheduling + NUMA first-touch + Separable Gaussian + AVX2/FMA
static void runCpuPipelineP13(const Image& src,
                              std::vector<float>& temp,
                              std::vector<uint8_t>& blur,
                              std::vector<uint8_t>& sobel,
                              Image& dst,
                              const std::vector<float>& g,
                              int k,
                              uint8_t threshold) {
    const int w = src.w;
    const int h = src.h;
    const int r = k / 2;

    // 1a. Separable Gaussian Horizontal Pass (AVX2 + FMA, 8 pixels per vector)
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        const uint8_t* srow = &src.data[static_cast<size_t>(y) * w];
        float* trow = &temp[static_cast<size_t>(y) * w];

        // Left border
        const int leftEnd = std::min(r, w);
        for (int x = 0; x < leftEnd; ++x) {
            float sum = 0.0f;
            for (int i = -r; i <= r; ++i) {
                int xx = clampi(x + i, 0, w - 1);
                sum += static_cast<float>(srow[xx]) * g[i + r];
            }
            trow[x] = sum;
        }

        // Interior AVX2
        int x = r;
        const int rightStart = std::max(r, w - r);
        for (; x + 7 < rightStart; x += 8) {
            __m256 acc = _mm256_setzero_ps();
            for (int i = -r; i <= r; ++i) {
                __m128i u8_8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&srow[x + i]));
                __m256i i32_8 = _mm256_cvtepu8_epi32(u8_8);
                __m256 f_8 = _mm256_cvtepi32_ps(i32_8);
                __m256 w_8 = _mm256_set1_ps(g[i + r]);
                acc = _mm256_fmadd_ps(f_8, w_8, acc);
            }
            _mm256_storeu_ps(&trow[x], acc);
        }

        // Scalar tail & right border
        for (; x < w; ++x) {
            float sum = 0.0f;
            for (int i = -r; i <= r; ++i) {
                int xx = clampi(x + i, 0, w - 1);
                sum += static_cast<float>(srow[xx]) * g[i + r];
            }
            trow[x] = sum;
        }
    }

    // 1b. Separable Gaussian Vertical Pass (row-major unit-stride AVX2 + FMA)
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 v255 = _mm256_set1_ps(255.0f);
    const __m256 vhalf = _mm256_set1_ps(0.5f);

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        uint8_t* brow = &blur[static_cast<size_t>(y) * w];
        int x = 0;
        for (; x + 7 < w; x += 8) {
            __m256 acc = _mm256_setzero_ps();
            for (int i = -r; i <= r; ++i) {
                int yy = clampi(y + i, 0, h - 1);
                __m256 t_8 = _mm256_loadu_ps(&temp[static_cast<size_t>(yy) * w + x]);
                __m256 w_8 = _mm256_set1_ps(g[i + r]);
                acc = _mm256_fmadd_ps(t_8, w_8, acc);
            }
            // Clamp [0, 255] and round to nearest
            acc = _mm256_min_ps(_mm256_max_ps(acc, vzero), v255);
            __m256 rounded = _mm256_floor_ps(_mm256_add_ps(acc, vhalf));
            __m256i i32 = _mm256_cvtps_epi32(rounded);
            // Pack 8 x 32-bit -> 8 x 8-bit
            __m128i lo = _mm256_castsi256_si128(i32);
            __m128i hi = _mm256_extracti128_si256(i32, 1);
            __m128i p16 = _mm_packus_epi32(lo, hi);
            __m128i p8 = _mm_packus_epi16(p16, p16);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(&brow[x]), p8);
        }
        for (; x < w; ++x) {
            float sum = 0.0f;
            for (int i = -r; i <= r; ++i) {
                int yy = clampi(y + i, 0, h - 1);
                sum += temp[static_cast<size_t>(yy) * w + x] * g[i + r];
            }
            brow[x] = clamp_u8_round(sum);
        }
    }

    // 2. Sobel 3x3 Magnitude (AVX2 + OpenMP)
    const __m256 vtwo = _mm256_set1_ps(2.0f);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        int ym1 = clampi(y - 1, 0, h - 1);
        int yp1 = clampi(y + 1, 0, h - 1);
        const uint8_t* r0 = &blur[static_cast<size_t>(ym1) * w];
        const uint8_t* r1 = &blur[static_cast<size_t>(y) * w];
        const uint8_t* r2 = &blur[static_cast<size_t>(yp1) * w];
        uint8_t* srow = &sobel[static_cast<size_t>(y) * w];

        auto load8f = [](const uint8_t* p) -> __m256 {
            __m128i u8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
            return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(u8));
        };

        // x = 0 border
        {
            int xm1 = 0, xp1 = std::min(1, w - 1);
            int gx = -r0[xm1] + r0[xp1] - 2 * r1[xm1] + 2 * r1[xp1] - r2[xm1] + r2[xp1];
            int gy = -r0[xm1] - 2 * r0[0] - r0[xp1] + r2[xm1] + 2 * r2[0] + r2[xp1];
            srow[0] = clamp_u8_round(std::sqrt(static_cast<float>(gx * gx + gy * gy)));
        }

        int x = 1;
        for (; x + 7 < w - 1; x += 8) {
            __m256 p00 = load8f(&r0[x - 1]);
            __m256 p01 = load8f(&r0[x]);
            __m256 p02 = load8f(&r0[x + 1]);
            __m256 p10 = load8f(&r1[x - 1]);
            __m256 p12 = load8f(&r1[x + 1]);
            __m256 p20 = load8f(&r2[x - 1]);
            __m256 p21 = load8f(&r2[x]);
            __m256 p22 = load8f(&r2[x + 1]);

            __m256 gx = _mm256_add_ps(
                _mm256_sub_ps(p02, p00),
                _mm256_add_ps(_mm256_mul_ps(vtwo, _mm256_sub_ps(p12, p10)),
                              _mm256_sub_ps(p22, p20)));
            __m256 gy = _mm256_add_ps(
                _mm256_sub_ps(p20, p00),
                _mm256_add_ps(_mm256_mul_ps(vtwo, _mm256_sub_ps(p21, p01)),
                              _mm256_sub_ps(p22, p02)));

            __m256 mag = _mm256_sqrt_ps(_mm256_fmadd_ps(gx, gx, _mm256_mul_ps(gy, gy)));
            mag = _mm256_min_ps(mag, v255);
            __m256 rounded = _mm256_floor_ps(_mm256_add_ps(mag, vhalf));
            __m256i i32 = _mm256_cvtps_epi32(rounded);
            __m128i lo = _mm256_castsi256_si128(i32);
            __m128i hi = _mm256_extracti128_si256(i32, 1);
            __m128i p16 = _mm_packus_epi32(lo, hi);
            __m128i p8 = _mm_packus_epi16(p16, p16);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(&srow[x]), p8);
        }

        for (; x < w; ++x) {
            int xm1 = clampi(x - 1, 0, w - 1);
            int xp1 = clampi(x + 1, 0, w - 1);
            int gx = -r0[xm1] + r0[xp1] - 2 * r1[xm1] + 2 * r1[xp1] - r2[xm1] + r2[xp1];
            int gy = -r0[xm1] - 2 * r0[x] - r0[xp1] + r2[xm1] + 2 * r2[x] + r2[xp1];
            srow[x] = clamp_u8_round(std::sqrt(static_cast<float>(gx * gx + gy * gy)));
        }
    }

    // 3. Binary Threshold (OpenMP static + compiler auto-vectorized AVX2)
    const size_t total = static_cast<size_t>(w) * h;
    uint8_t* dstPtr = dst.data.data();
    const uint8_t* sobelPtr = sobel.data();
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < total; ++i) {
        dstPtr[i] = (sobelPtr[i] >= threshold) ? 255 : 0;
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printUsage(argv[0]);
        return 1;
    }

    std::string inputPath = argv[1];
    int k = 7;
    float sigma = 1.0f;
    uint8_t threshold = 128;
    int threads = omp_get_max_threads();
    int runs = 10;
    int warmup = 1;
    bool verify = false;
    std::string outPath;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--kernel" && i + 1 < argc) k = std::atoi(argv[++i]);
        else if (arg == "--sigma" && i + 1 < argc) sigma = static_cast<float>(std::atof(argv[++i]));
        else if (arg == "--thresh" && i + 1 < argc) threshold = static_cast<uint8_t>(std::atoi(argv[++i]));
        else if (arg == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (arg == "--runs" && i + 1 < argc) runs = std::atoi(argv[++i]);
        else if (arg == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if (arg == "--verify") verify = true;
        else if (arg == "--out" && i + 1 < argc) outPath = argv[++i];
        else {
            printUsage(argv[0]);
            return 1;
        }
    }

    omp_set_num_threads(threads);

    try {
        Image src = readPGM(inputPath);
        const size_t n = static_cast<size_t>(src.w) * src.h;
        const std::vector<float> g = makeGaussian1D(k, sigma);

        // Pre-allocate with NUMA first-touch initialization outside timed loop
        std::vector<float> temp(n);
        std::vector<uint8_t> blur(n);
        std::vector<uint8_t> sobel(n);
        Image dst{src.w, src.h, std::vector<uint8_t>(n)};

        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) {
            temp[i] = 0.0f;
            blur[i] = 0;
            sobel[i] = 0;
            dst.data[i] = 0;
        }

        int verifyErr = 0;
        if (verify) {
            runCpuPipelineP13(src, temp, blur, sobel, dst, g, k, threshold);
            Image refDst, refBlur, refSobel;
            runSequentialPipelineRef(src, refDst, k, sigma, threshold, &refBlur, &refSobel);
            Image sobelImg{src.w, src.h, sobel};
            verifyErr = maxAbsDiff(sobelImg, refSobel);
            double mismatch = mismatchRate(dst, refDst) * 100.0;
            std::cerr << "VERIFY cpu_p13: sobel_max_diff=" << verifyErr
                      << ", thresh_mismatch_pct=" << std::fixed << std::setprecision(4) << mismatch << "%\n";
        }

        const double mp = static_cast<double>(n) / 1e6;
        for (int r = 0; r < warmup + runs; ++r) {
            auto t0 = std::chrono::high_resolution_clock::now();
            runCpuPipelineP13(src, temp, blur, sobel, dst, g, k, threshold);
            auto t1 = std::chrono::high_resolution_clock::now();

            if (r >= warmup) {
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                double mps = mp / (ms / 1000.0);
                std::cout << "RUN," << (r - warmup + 1) << ","
                          << std::fixed << std::setprecision(4)
                          << ms << "," << ms << ",0.0000,"
                          << mps << "," << verifyErr << "\n";
            }
        }

        if (!outPath.empty()) {
            writePGM(outPath, dst);
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
