#include "common.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <chrono>

static void printUsage(const char* prog) {
    std::cerr << "Usage: " << prog << " <input.pgm> [--kernel 7] [--sigma 1.0] [--thresh 128] "
              << "[--threads 8] [--runs 10] [--warmup 3] [--verify]\n";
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
    int threads = 8;
    int runs = 10;
    int warmup = 3;
    bool verify = false;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--kernel" && i + 1 < argc) k = std::atoi(argv[++i]);
        else if (arg == "--sigma" && i + 1 < argc) sigma = static_cast<float>(std::atof(argv[++i]));
        else if (arg == "--thresh" && i + 1 < argc) threshold = static_cast<uint8_t>(std::atoi(argv[++i]));
        else if (arg == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (arg == "--runs" && i + 1 < argc) runs = std::atoi(argv[++i]);
        else if (arg == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if (arg == "--verify") verify = true;
        else {
            printUsage(argv[0]);
            return 1;
        }
    }

    cv::setNumThreads(threads);

    try {
        Image src = readPGM(inputPath);
        const int w = src.w;
        const int h = src.h;
        const double mp = static_cast<double>(w) * h / 1e6;

        cv::Mat cvSrc(h, w, CV_8UC1, src.data.data());
        cv::Mat cvBlur(h, w, CV_8UC1);
        cv::Mat cvGx(h, w, CV_32FC1);
        cv::Mat cvGy(h, w, CV_32FC1);
        cv::Mat cvMag(h, w, CV_32FC1);
        cv::Mat cvSobel(h, w, CV_8UC1);
        cv::Mat cvDst(h, w, CV_8UC1);

        auto runOnce = [&]() {
            cv::GaussianBlur(cvSrc, cvBlur, cv::Size(k, k), sigma, sigma, cv::BORDER_REPLICATE);
            cv::Sobel(cvBlur, cvGx, CV_32F, 1, 0, 3, 1.0, 0.0, cv::BORDER_REPLICATE);
            cv::Sobel(cvBlur, cvGy, CV_32F, 0, 1, 3, 1.0, 0.0, cv::BORDER_REPLICATE);
            cv::magnitude(cvGx, cvGy, cvMag);
            cvMag.convertTo(cvSobel, CV_8U);
            cv::threshold(cvSobel, cvDst, static_cast<double>(threshold), 255.0, cv::THRESH_BINARY);
        };

        int verifyErr = 0;
        if (verify) {
            runOnce();
            Image refDst, refBlur, refSobel;
            runSequentialPipelineRef(src, refDst, k, sigma, threshold, &refBlur, &refSobel);
            Image cvSobelImg{w, h, std::vector<uint8_t>(cvSobel.data, cvSobel.data + static_cast<size_t>(w) * h)};
            Image cvDstImg{w, h, std::vector<uint8_t>(cvDst.data, cvDst.data + static_cast<size_t>(w) * h)};
            verifyErr = maxAbsDiff(cvSobelImg, refSobel);
            double mismatch = mismatchRate(cvDstImg, refDst) * 100.0;
            std::cerr << "VERIFY opencv: sobel_max_diff=" << verifyErr
                      << ", thresh_mismatch_pct=" << std::fixed << std::setprecision(4) << mismatch << "%\n";
        }

        for (int r = 0; r < warmup + runs; ++r) {
            auto t0 = std::chrono::high_resolution_clock::now();
            runOnce();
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
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
