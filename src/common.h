#ifndef TEAM16_COMMON_H
#define TEAM16_COMMON_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Image {
    int w = 0;
    int h = 0;
    std::vector<uint8_t> data;
};

inline int clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline uint8_t clamp_u8_round(float v) {
    int iv = static_cast<int>(std::lround(v));
    if (iv < 0) return 0;
    if (iv > 255) return 255;
    return static_cast<uint8_t>(iv);
}

inline Image readPGM(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open PGM file: " + path);

    std::string magic;
    in >> magic;
    if (magic != "P5") throw std::runtime_error("Expected P5 PGM: " + path);

    auto skipComments = [&]() {
        in >> std::ws;
        while (in.peek() == '#') {
            std::string dummy;
            std::getline(in, dummy);
            in >> std::ws;
        }
    };

    skipComments();
    int w = 0, h = 0, maxv = 0;
    in >> w;
    skipComments();
    in >> h;
    skipComments();
    in >> maxv;
    if (!in || w <= 0 || h <= 0 || maxv != 255) {
        throw std::runtime_error("Invalid PGM header in: " + path);
    }
    in.get(); // consume single whitespace byte after maxv

    Image img;
    img.w = w;
    img.h = h;
    img.data.resize(static_cast<size_t>(w) * h);
    if (!in.read(reinterpret_cast<char*>(img.data.data()), static_cast<std::streamsize>(img.data.size()))) {
        throw std::runtime_error("Truncated PGM pixel data in: " + path);
    }
    return img;
}

inline void writePGM(const std::string& path, const Image& img) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot write PGM file: " + path);
    out << "P5\n" << img.w << " " << img.h << "\n255\n";
    out.write(reinterpret_cast<const char*>(img.data.data()), static_cast<std::streamsize>(img.data.size()));
    if (!out) throw std::runtime_error("Failed writing PGM file: " + path);
}

inline std::vector<float> makeGaussian1D(int k, float sigma) {
    if (k < 3 || (k % 2) == 0) {
        throw std::runtime_error("Kernel size must be odd >= 3");
    }
    std::vector<float> g(k);
    int r = k / 2;
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
        int x = i - r;
        double val = std::exp(-(x * x) / (2.0 * sigma * sigma));
        g[i] = static_cast<float>(val);
        sum += val;
    }
    for (int i = 0; i < k; ++i) {
        g[i] = static_cast<float>(g[i] / sum);
    }
    return g;
}

// Reference sequential pipeline (used for verification & pipeline_seq)
inline void runSequentialPipelineRef(const Image& src,
                                     Image& dst,
                                     int k,
                                     float sigma,
                                     uint8_t threshold,
                                     Image* outBlur = nullptr,
                                     Image* outSobel = nullptr) {
    const int w = src.w;
    const int h = src.h;
    const int r = k / 2;
    const std::vector<float> g = makeGaussian1D(k, sigma);

    std::vector<float> temp(static_cast<size_t>(w) * h);
    std::vector<uint8_t> blur(static_cast<size_t>(w) * h);
    std::vector<uint8_t> sobel(static_cast<size_t>(w) * h);
    dst.w = w;
    dst.h = h;
    dst.data.resize(static_cast<size_t>(w) * h);

    // 1a. Gaussian horizontal
    for (int y = 0; y < h; ++y) {
        const uint8_t* srow = &src.data[static_cast<size_t>(y) * w];
        float* trow = &temp[static_cast<size_t>(y) * w];
        for (int x = 0; x < w; ++x) {
            float sum = 0.0f;
            for (int i = -r; i <= r; ++i) {
                int xx = clampi(x + i, 0, w - 1);
                sum += static_cast<float>(srow[xx]) * g[i + r];
            }
            trow[x] = sum;
        }
    }

    // 1b. Gaussian vertical
    for (int y = 0; y < h; ++y) {
        uint8_t* brow = &blur[static_cast<size_t>(y) * w];
        for (int x = 0; x < w; ++x) {
            float sum = 0.0f;
            for (int i = -r; i <= r; ++i) {
                int yy = clampi(y + i, 0, h - 1);
                sum += temp[static_cast<size_t>(yy) * w + x] * g[i + r];
            }
            brow[x] = clamp_u8_round(sum);
        }
    }

    // 2. Sobel 3x3 magnitude
    for (int y = 0; y < h; ++y) {
        int ym1 = clampi(y - 1, 0, h - 1);
        int yp1 = clampi(y + 1, 0, h - 1);
        const uint8_t* r0 = &blur[static_cast<size_t>(ym1) * w];
        const uint8_t* r1 = &blur[static_cast<size_t>(y) * w];
        const uint8_t* r2 = &blur[static_cast<size_t>(yp1) * w];
        uint8_t* srow = &sobel[static_cast<size_t>(y) * w];
        for (int x = 0; x < w; ++x) {
            int xm1 = clampi(x - 1, 0, w - 1);
            int xp1 = clampi(x + 1, 0, w - 1);

            int p00 = r0[xm1], p01 = r0[x], p02 = r0[xp1];
            int p10 = r1[xm1],              p12 = r1[xp1];
            int p20 = r2[xm1], p21 = r2[x], p22 = r2[xp1];

            int gx = -p00 + p02 - 2 * p10 + 2 * p12 - p20 + p22;
            int gy = -p00 - 2 * p01 - p02 + p20 + 2 * p21 + p22;
            float mag = std::sqrt(static_cast<float>(gx * gx + gy * gy));
            srow[x] = clamp_u8_round(mag);
        }
    }

    // 3. Binary threshold
    for (size_t i = 0; i < sobel.size(); ++i) {
        dst.data[i] = (sobel[i] >= threshold) ? 255 : 0;
    }

    if (outBlur) {
        outBlur->w = w;
        outBlur->h = h;
        outBlur->data = std::move(blur);
    }
    if (outSobel) {
        outSobel->w = w;
        outSobel->h = h;
        outSobel->data = std::move(sobel);
    }
}

inline int maxAbsDiff(const Image& a, const Image& b) {
    if (a.w != b.w || a.h != b.h || a.data.size() != b.data.size()) return 255;
    int maxd = 0;
    for (size_t i = 0; i < a.data.size(); ++i) {
        int d = std::abs(static_cast<int>(a.data[i]) - static_cast<int>(b.data[i]));
        if (d > maxd) maxd = d;
    }
    return maxd;
}

inline double meanAbsDiff(const Image& a, const Image& b) {
    if (a.w != b.w || a.h != b.h || a.data.size() != b.data.size()) return 255.0;
    long long sum = 0;
    for (size_t i = 0; i < a.data.size(); ++i) {
        sum += std::abs(static_cast<int>(a.data[i]) - static_cast<int>(b.data[i]));
    }
    return static_cast<double>(sum) / static_cast<double>(a.data.size());
}

// Fraction of pixels that differ (useful after binary thresholding where 1 grey-level rounding before threshold can flip a borderline pixel)
inline double mismatchRate(const Image& a, const Image& b) {
    if (a.w != b.w || a.h != b.h || a.data.size() != b.data.size()) return 1.0;
    size_t diff = 0;
    for (size_t i = 0; i < a.data.size(); ++i) {
        if (a.data[i] != b.data[i]) ++diff;
    }
    return static_cast<double>(diff) / static_cast<double>(a.data.size());
}

#endif // TEAM16_COMMON_H
