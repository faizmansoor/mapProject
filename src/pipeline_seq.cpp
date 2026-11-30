#include "common.h"

#include <chrono>
#include <cstring>

static void printUsage(const char* prog) {
    std::cerr << "Usage: " << prog << " <input.pgm> [--kernel 7] [--sigma 1.0] [--thresh 128] "
              << "[--runs 10] [--warmup 1] [--out output.pgm]\n";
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
    int runs = 10;
    int warmup = 1;
    std::string outPath;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--kernel" && i + 1 < argc) k = std::atoi(argv[++i]);
        else if (arg == "--sigma" && i + 1 < argc) sigma = static_cast<float>(std::atof(argv[++i]));
        else if (arg == "--thresh" && i + 1 < argc) threshold = static_cast<uint8_t>(std::atoi(argv[++i]));
        else if (arg == "--runs" && i + 1 < argc) runs = std::atoi(argv[++i]);
        else if (arg == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if (arg == "--out" && i + 1 < argc) outPath = argv[++i];
        else {
            printUsage(argv[0]);
            return 1;
        }
    }

    try {
        Image src = readPGM(inputPath);
        Image dst;
        const double mp = static_cast<double>(src.w) * src.h / 1e6;

        for (int r = 0; r < warmup + runs; ++r) {
            auto t0 = std::chrono::high_resolution_clock::now();
            runSequentialPipelineRef(src, dst, k, sigma, threshold);
            auto t1 = std::chrono::high_resolution_clock::now();

            if (r >= warmup) {
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                double mps = mp / (ms / 1000.0);
                std::cout << "RUN," << (r - warmup + 1) << ","
                          << std::fixed << std::setprecision(4)
                          << ms << "," << ms << ",0.0000,"
                          << mps << ",0\n";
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
