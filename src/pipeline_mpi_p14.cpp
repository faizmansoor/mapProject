#include "common.h"

#include <cstring>
#include <mpi.h>

static void printUsage(const char* prog) {
    std::cerr << "Usage: " << prog << " <input.pgm> [--kernel 7] [--sigma 1.0] [--thresh 128] "
              << "[--runs 10] [--warmup 1] [--verify] [--out output.pgm]\n";
}

// Compute 1D block start/length for coordinate c out of P ranks over N total elements
static inline void splitRange(int N, int P, int c, int& start, int& len) {
    int base = N / P;
    int rem = N % P;
    start = c * base + std::min(c, rem);
    len = base + (c < rem ? 1 : 0);
}

// Exchange left/right halo columns of width `r` on a `localH x (localW + 2*r)` float buffer
template <typename T>
static void exchangeHorizHalosNonBlocking(std::vector<T>& buf,
                                          int localW,
                                          int localH,
                                          int r,
                                          int leftRank,
                                          int rightRank,
                                          MPI_Datatype mpiType,
                                          MPI_Comm comm,
                                          MPI_Request reqs[4],
                                          int tagBase) {
    const int stride = localW + 2 * r;
    MPI_Datatype colType;
    MPI_Type_vector(localH, r, stride, mpiType, &colType);
    MPI_Type_commit(&colType);

    T* leftHalo = &buf[0];
    T* leftInterior = &buf[r];
    T* rightInterior = &buf[localW];
    T* rightHalo = &buf[r + localW];

    MPI_Irecv(leftHalo, 1, colType, leftRank, tagBase, comm, &reqs[0]);
    MPI_Irecv(rightHalo, 1, colType, rightRank, tagBase + 1, comm, &reqs[1]);
    MPI_Isend(leftInterior, 1, colType, leftRank, tagBase + 1, comm, &reqs[2]);
    MPI_Isend(rightInterior, 1, colType, rightRank, tagBase, comm, &reqs[3]);

    // Note: type can be freed immediately after posting in MPI (ref-counted internally until wait completes)
    MPI_Type_free(&colType);
}

template <typename T>
static void clampHorizBoundary(std::vector<T>& buf,
                               int localW,
                               int localH,
                               int r,
                               bool isLeftGlobal,
                               bool isRightGlobal) {
    const int stride = localW + 2 * r;
    for (int y = 0; y < localH; ++y) {
        T* row = &buf[static_cast<size_t>(y) * stride];
        if (isLeftGlobal) {
            for (int c = 0; c < r; ++c) row[c] = row[r];
        }
        if (isRightGlobal) {
            for (int c = 0; c < r; ++c) row[r + localW + c] = row[r + localW - 1];
        }
    }
}

template <typename T>
static void exchangeVertHalosNonBlocking(std::vector<T>& buf,
                                         int localW,
                                         int localH,
                                         int r,
                                         int upRank,
                                         int downRank,
                                         MPI_Datatype mpiType,
                                         MPI_Comm comm,
                                         MPI_Request reqs[4],
                                         int tagBase) {
    const int count = r * localW;
    T* topHalo = &buf[0];
    T* topInterior = &buf[static_cast<size_t>(r) * localW];
    T* botInterior = &buf[static_cast<size_t>(localH) * localW];
    T* botHalo = &buf[static_cast<size_t>(r + localH) * localW];

    MPI_Irecv(topHalo, count, mpiType, upRank, tagBase, comm, &reqs[0]);
    MPI_Irecv(botHalo, count, mpiType, downRank, tagBase + 1, comm, &reqs[1]);
    MPI_Isend(topInterior, count, mpiType, upRank, tagBase + 1, comm, &reqs[2]);
    MPI_Isend(botInterior, count, mpiType, downRank, tagBase, comm, &reqs[3]);
}

template <typename T>
static void clampVertBoundary(std::vector<T>& buf,
                              int localW,
                              int localH,
                              int r,
                              bool isTopGlobal,
                              bool isBotGlobal) {
    if (isTopGlobal) {
        const T* srcRow = &buf[static_cast<size_t>(r) * localW];
        for (int row = 0; row < r; ++row) {
            std::memcpy(&buf[static_cast<size_t>(row) * localW], srcRow, static_cast<size_t>(localW) * sizeof(T));
        }
    }
    if (isBotGlobal) {
        const T* srcRow = &buf[static_cast<size_t>(r + localH - 1) * localW];
        for (int row = 0; row < r; ++row) {
            std::memcpy(&buf[static_cast<size_t>(r + localH + row) * localW], srcRow, static_cast<size_t>(localW) * sizeof(T));
        }
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0, worldSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);

    if (argc < 2) {
        if (rank == 0) printUsage(argv[0]);
        MPI_Finalize();
        return 1;
    }

    std::string inputPath = argv[1];
    int k = 7;
    float sigma = 1.0f;
    uint8_t threshold = 128;
    int runs = 10;
    int warmup = 1;
    bool verify = false;
    std::string outPath;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--kernel" && i + 1 < argc) k = std::atoi(argv[++i]);
        else if (arg == "--sigma" && i + 1 < argc) sigma = static_cast<float>(std::atof(argv[++i]));
        else if (arg == "--thresh" && i + 1 < argc) threshold = static_cast<uint8_t>(std::atoi(argv[++i]));
        else if (arg == "--runs" && i + 1 < argc) runs = std::atoi(argv[++i]);
        else if (arg == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if (arg == "--verify") verify = true;
        else if (arg == "--out" && i + 1 < argc) outPath = argv[++i];
        else {
            if (rank == 0) printUsage(argv[0]);
            MPI_Finalize();
            return 1;
        }
    }

    const int r = k / 2;
    const std::vector<float> g = makeGaussian1D(k, sigma);

    Image globalSrc;
    int imgW = 0, imgH = 0;
    if (rank == 0) {
        globalSrc = readPGM(inputPath);
        imgW = globalSrc.w;
        imgH = globalSrc.h;
    }

    MPI_Bcast(&imgW, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&imgH, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // 2D Cartesian topology (P14-style)
    int dims[2] = {0, 0};
    MPI_Dims_create(worldSize, 2, dims);
    int periods[2] = {0, 0};
    MPI_Comm cartComm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &cartComm);

    int cartRank = 0;
    int coords[2] = {0, 0};
    MPI_Comm_rank(cartComm, &cartRank);
    MPI_Cart_coords(cartComm, cartRank, 2, coords);

    int upRank, downRank, leftRank, rightRank;
    MPI_Cart_shift(cartComm, 0, 1, &upRank, &downRank);
    MPI_Cart_shift(cartComm, 1, 1, &leftRank, &rightRank);

    int yStart = 0, localH = 0, xStart = 0, localW = 0;
    splitRange(imgH, dims[0], coords[0], yStart, localH);
    splitRange(imgW, dims[1], coords[1], xStart, localW);

    if (localW < r || localH < r) {
        if (cartRank == 0) {
            std::cerr << "Error: local tile (" << localW << "x" << localH
                      << ") smaller than halo radius " << r << "\n";
        }
        MPI_Comm_free(&cartComm);
        MPI_Finalize();
        return 1;
    }

    // Gather tile metadata on cartRank 0 for Scatterv/Gatherv packing/unpacking
    std::vector<int> allMeta;
    int myMeta[4] = {yStart, localH, xStart, localW};
    if (cartRank == 0) allMeta.resize(worldSize * 4);
    MPI_Gather(myMeta, 4, MPI_INT, allMeta.data(), 4, MPI_INT, 0, cartComm);

    std::vector<int> counts, displs;
    std::vector<uint8_t> packedSend, packedRecv;
    Image globalDst;
    if (cartRank == 0) {
        counts.resize(worldSize);
        displs.resize(worldSize);
        int offset = 0;
        for (int p = 0; p < worldSize; ++p) {
            int lh = allMeta[p * 4 + 1];
            int lw = allMeta[p * 4 + 3];
            counts[p] = lh * lw;
            displs[p] = offset;
            offset += counts[p];
        }
        packedSend.resize(static_cast<size_t>(imgW) * imgH);
        packedRecv.resize(static_cast<size_t>(imgW) * imgH);
        globalDst.w = imgW;
        globalDst.h = imgH;
        globalDst.data.resize(static_cast<size_t>(imgW) * imgH);
    }

    const size_t localN = static_cast<size_t>(localW) * localH;
    std::vector<uint8_t> localSrc(localN);
    std::vector<uint8_t> localDst(localN);

    // Stage buffers with halo padding
    std::vector<uint8_t> gaussHInput(static_cast<size_t>(localH) * (localW + 2 * r));
    std::vector<float> gaussVInput(static_cast<size_t>(localH + 2 * r) * localW);
    std::vector<uint8_t> blurTile(localN);
    // Sobel needs 1-pixel halo in both dims -> (localH + 2) x (localW + 2)
    // We achieve this cleanly in two non-blocking steps: exchange rows (including top/bot), then exchange cols on (localH + 2) rows!
    std::vector<uint8_t> sobelPad(static_cast<size_t>(localH + 2) * (localW + 2));
    std::vector<uint8_t> sobelTile(localN);

    const bool isTopGlobal = (coords[0] == 0);
    const bool isBotGlobal = (coords[0] == dims[0] - 1);
    const bool isLeftGlobal = (coords[1] == 0);
    const bool isRightGlobal = (coords[1] == dims[1] - 1);

    int verifyErr = 0;
    const double mp = static_cast<double>(imgW) * imgH / 1e6;

    for (int iter = 0; iter < warmup + runs; ++iter) {
        MPI_Barrier(cartComm);
        double tTotal0 = MPI_Wtime();

        // --- Scatterv (pack on rank 0 + MPI_Scatterv) ---
        double tScat0 = MPI_Wtime();
        if (cartRank == 0) {
            for (int p = 0; p < worldSize; ++p) {
                int ys = allMeta[p * 4 + 0];
                int lh = allMeta[p * 4 + 1];
                int xs = allMeta[p * 4 + 2];
                int lw = allMeta[p * 4 + 3];
                uint8_t* dst = &packedSend[displs[p]];
                for (int y = 0; y < lh; ++y) {
                    std::memcpy(dst + static_cast<size_t>(y) * lw,
                                &globalSrc.data[static_cast<size_t>(ys + y) * imgW + xs],
                                static_cast<size_t>(lw));
                }
            }
        }
        MPI_Scatterv(packedSend.data(), counts.data(), displs.data(), MPI_UNSIGNED_CHAR,
                     localSrc.data(), static_cast<int>(localN), MPI_UNSIGNED_CHAR, 0, cartComm);
        double tScat1 = MPI_Wtime();

        double computeTime = 0.0;
        double commWaitTime = 0.0;

        // --- Stage 1a: Gaussian Horizontal Pass (non-blocking column halo + interior overlap) ---
        const int hStride = localW + 2 * r;
        for (int y = 0; y < localH; ++y) {
            std::memcpy(&gaussHInput[static_cast<size_t>(y) * hStride + r],
                        &localSrc[static_cast<size_t>(y) * localW],
                        static_cast<size_t>(localW));
        }

        MPI_Request hReqs[4];
        exchangeHorizHalosNonBlocking(gaussHInput, localW, localH, r,
                                      leftRank, rightRank, MPI_UNSIGNED_CHAR, cartComm, hReqs, 100);

        double tComp0 = MPI_Wtime();
        // Interior columns [r, localW - r)
        for (int y = 0; y < localH; ++y) {
            const uint8_t* srow = &gaussHInput[static_cast<size_t>(y) * hStride + r];
            float* trow = &gaussVInput[static_cast<size_t>(y + r) * localW];
            for (int x = r; x < localW - r; ++x) {
                float sum = 0.0f;
                for (int i = -r; i <= r; ++i) {
                    sum += static_cast<float>(srow[x + i]) * g[i + r];
                }
                trow[x] = sum;
            }
        }
        computeTime += (MPI_Wtime() - tComp0);

        double tWait0 = MPI_Wtime();
        MPI_Waitall(4, hReqs, MPI_STATUSES_IGNORE);
        commWaitTime += (MPI_Wtime() - tWait0);

        clampHorizBoundary(gaussHInput, localW, localH, r, isLeftGlobal, isRightGlobal);

        tComp0 = MPI_Wtime();
        // Left & right border columns
        for (int y = 0; y < localH; ++y) {
            const uint8_t* srow = &gaussHInput[static_cast<size_t>(y) * hStride + r];
            float* trow = &gaussVInput[static_cast<size_t>(y + r) * localW];
            for (int x = 0; x < r; ++x) {
                float sum = 0.0f;
                for (int i = -r; i <= r; ++i) sum += static_cast<float>(srow[x + i]) * g[i + r];
                trow[x] = sum;
            }
            for (int x = std::max(r, localW - r); x < localW; ++x) {
                float sum = 0.0f;
                for (int i = -r; i <= r; ++i) sum += static_cast<float>(srow[x + i]) * g[i + r];
                trow[x] = sum;
            }
        }
        computeTime += (MPI_Wtime() - tComp0);

        // --- Stage 1b: Gaussian Vertical Pass (non-blocking row halo + interior overlap) ---
        MPI_Request vReqs[4];
        exchangeVertHalosNonBlocking(gaussVInput, localW, localH, r,
                                     upRank, downRank, MPI_FLOAT, cartComm, vReqs, 200);

        tComp0 = MPI_Wtime();
        for (int y = r; y < localH - r; ++y) {
            uint8_t* brow = &blurTile[static_cast<size_t>(y) * localW];
            for (int x = 0; x < localW; ++x) {
                float sum = 0.0f;
                for (int i = -r; i <= r; ++i) {
                    sum += gaussVInput[static_cast<size_t>(y + r + i) * localW + x] * g[i + r];
                }
                brow[x] = clamp_u8_round(sum);
            }
        }
        computeTime += (MPI_Wtime() - tComp0);

        tWait0 = MPI_Wtime();
        MPI_Waitall(4, vReqs, MPI_STATUSES_IGNORE);
        commWaitTime += (MPI_Wtime() - tWait0);

        clampVertBoundary(gaussVInput, localW, localH, r, isTopGlobal, isBotGlobal);

        tComp0 = MPI_Wtime();
        for (int y = 0; y < r; ++y) {
            uint8_t* brow = &blurTile[static_cast<size_t>(y) * localW];
            for (int x = 0; x < localW; ++x) {
                float sum = 0.0f;
                for (int i = -r; i <= r; ++i) {
                    sum += gaussVInput[static_cast<size_t>(y + r + i) * localW + x] * g[i + r];
                }
                brow[x] = clamp_u8_round(sum);
            }
        }
        for (int y = std::max(r, localH - r); y < localH; ++y) {
            uint8_t* brow = &blurTile[static_cast<size_t>(y) * localW];
            for (int x = 0; x < localW; ++x) {
                float sum = 0.0f;
                for (int i = -r; i <= r; ++i) {
                    sum += gaussVInput[static_cast<size_t>(y + r + i) * localW + x] * g[i + r];
                }
                brow[x] = clamp_u8_round(sum);
            }
        }
        computeTime += (MPI_Wtime() - tComp0);

        // --- Stage 2: Sobel 3x3 (2D halo with interior overlap) ---
        const int sStride = localW + 2;
        for (int y = 0; y < localH; ++y) {
            std::memcpy(&sobelPad[static_cast<size_t>(y + 1) * sStride + 1],
                        &blurTile[static_cast<size_t>(y) * localW],
                        static_cast<size_t>(localW));
        }

        // First exchange top/bottom rows (width localW at offset +1) with overlap on interior
        MPI_Request sRowReqs[4];
        MPI_Irecv(&sobelPad[1], localW, MPI_UNSIGNED_CHAR, upRank, 300, cartComm, &sRowReqs[0]);
        MPI_Irecv(&sobelPad[static_cast<size_t>(localH + 1) * sStride + 1], localW, MPI_UNSIGNED_CHAR, downRank, 301, cartComm, &sRowReqs[1]);
        MPI_Isend(&sobelPad[static_cast<size_t>(1) * sStride + 1], localW, MPI_UNSIGNED_CHAR, upRank, 301, cartComm, &sRowReqs[2]);
        MPI_Isend(&sobelPad[static_cast<size_t>(localH) * sStride + 1], localW, MPI_UNSIGNED_CHAR, downRank, 300, cartComm, &sRowReqs[3]);

        // Compute Sobel interior [1..localH-1) x [1..localW-1) while rows are in flight
        tComp0 = MPI_Wtime();
        for (int y = 1; y < localH - 1; ++y) {
            const uint8_t* r0 = &sobelPad[static_cast<size_t>(y) * sStride + 1];
            const uint8_t* r1 = &sobelPad[static_cast<size_t>(y + 1) * sStride + 1];
            const uint8_t* r2 = &sobelPad[static_cast<size_t>(y + 2) * sStride + 1];
            uint8_t* outRow = &sobelTile[static_cast<size_t>(y) * localW];
            for (int x = 1; x < localW - 1; ++x) {
                int gx = -r0[x - 1] + r0[x + 1] - 2 * r1[x - 1] + 2 * r1[x + 1] - r2[x - 1] + r2[x + 1];
                int gy = -r0[x - 1] - 2 * r0[x] - r0[x + 1] + r2[x - 1] + 2 * r2[x] + r2[x + 1];
                outRow[x] = clamp_u8_round(std::sqrt(static_cast<float>(gx * gx + gy * gy)));
            }
        }
        computeTime += (MPI_Wtime() - tComp0);

        tWait0 = MPI_Wtime();
        MPI_Waitall(4, sRowReqs, MPI_STATUSES_IGNORE);
        commWaitTime += (MPI_Wtime() - tWait0);

        if (isTopGlobal) {
            std::memcpy(&sobelPad[1], &sobelPad[sStride + 1], localW);
        }
        if (isBotGlobal) {
            std::memcpy(&sobelPad[static_cast<size_t>(localH + 1) * sStride + 1],
                        &sobelPad[static_cast<size_t>(localH) * sStride + 1], localW);
        }

        // Now exchange full (localH + 2) left/right columns (includes diagonal corners!)
        MPI_Datatype sColType;
        MPI_Type_vector(localH + 2, 1, sStride, MPI_UNSIGNED_CHAR, &sColType);
        MPI_Type_commit(&sColType);
        MPI_Request sColReqs[4];
        MPI_Irecv(&sobelPad[0], 1, sColType, leftRank, 302, cartComm, &sColReqs[0]);
        MPI_Irecv(&sobelPad[localW + 1], 1, sColType, rightRank, 303, cartComm, &sColReqs[1]);
        MPI_Isend(&sobelPad[1], 1, sColType, leftRank, 303, cartComm, &sColReqs[2]);
        MPI_Isend(&sobelPad[localW], 1, sColType, rightRank, 302, cartComm, &sColReqs[3]);

        tWait0 = MPI_Wtime();
        MPI_Waitall(4, sColReqs, MPI_STATUSES_IGNORE);
        commWaitTime += (MPI_Wtime() - tWait0);
        MPI_Type_free(&sColType);

        if (isLeftGlobal) {
            for (int y = 0; y < localH + 2; ++y) sobelPad[static_cast<size_t>(y) * sStride] = sobelPad[static_cast<size_t>(y) * sStride + 1];
        }
        if (isRightGlobal) {
            for (int y = 0; y < localH + 2; ++y) sobelPad[static_cast<size_t>(y) * sStride + localW + 1] = sobelPad[static_cast<size_t>(y) * sStride + localW];
        }

        // Compute Sobel border ring (top row, bottom row, left col, right col)
        tComp0 = MPI_Wtime();
        auto evalSobelBorder = [&](int y, int x) {
            const uint8_t* r0 = &sobelPad[static_cast<size_t>(y) * sStride + 1];
            const uint8_t* r1 = &sobelPad[static_cast<size_t>(y + 1) * sStride + 1];
            const uint8_t* r2 = &sobelPad[static_cast<size_t>(y + 2) * sStride + 1];
            int gx = -r0[x - 1] + r0[x + 1] - 2 * r1[x - 1] + 2 * r1[x + 1] - r2[x - 1] + r2[x + 1];
            int gy = -r0[x - 1] - 2 * r0[x] - r0[x + 1] + r2[x - 1] + 2 * r2[x] + r2[x + 1];
            sobelTile[static_cast<size_t>(y) * localW + x] =
                clamp_u8_round(std::sqrt(static_cast<float>(gx * gx + gy * gy)));
        };
        for (int x = 0; x < localW; ++x) {
            evalSobelBorder(0, x);
            if (localH > 1) evalSobelBorder(localH - 1, x);
        }
        for (int y = 1; y < localH - 1; ++y) {
            evalSobelBorder(y, 0);
            if (localW > 1) evalSobelBorder(y, localW - 1);
        }

        // --- Stage 3: Binary Threshold ---
        for (size_t i = 0; i < localN; ++i) {
            localDst[i] = (sobelTile[i] >= threshold) ? 255 : 0;
        }
        computeTime += (MPI_Wtime() - tComp0);

        // --- Gatherv ---
        double tGath0 = MPI_Wtime();
        MPI_Gatherv(localDst.data(), static_cast<int>(localN), MPI_UNSIGNED_CHAR,
                    packedRecv.data(), counts.data(), displs.data(), MPI_UNSIGNED_CHAR, 0, cartComm);
        if (cartRank == 0) {
            for (int p = 0; p < worldSize; ++p) {
                int ys = allMeta[p * 4 + 0];
                int lh = allMeta[p * 4 + 1];
                int xs = allMeta[p * 4 + 2];
                int lw = allMeta[p * 4 + 3];
                const uint8_t* srcPtr = &packedRecv[displs[p]];
                for (int y = 0; y < lh; ++y) {
                    std::memcpy(&globalDst.data[static_cast<size_t>(ys + y) * imgW + xs],
                                srcPtr + static_cast<size_t>(y) * lw,
                                static_cast<size_t>(lw));
                }
            }
        }
        double tGath1 = MPI_Wtime();

        double totalTime = MPI_Wtime() - tTotal0;
        double scatterTime = tScat1 - tScat0;
        double gatherTime = tGath1 - tGath0;
        double transferTime = scatterTime + gatherTime + commWaitTime;

        double maxTotal = 0, maxCompute = 0, maxTransfer = 0;
        MPI_Reduce(&totalTime, &maxTotal, 1, MPI_DOUBLE, MPI_MAX, 0, cartComm);
        MPI_Reduce(&computeTime, &maxCompute, 1, MPI_DOUBLE, MPI_MAX, 0, cartComm);
        MPI_Reduce(&transferTime, &maxTransfer, 1, MPI_DOUBLE, MPI_MAX, 0, cartComm);

        if (cartRank == 0 && iter == 0 && verify) {
            Image refDst;
            runSequentialPipelineRef(globalSrc, refDst, k, sigma, threshold);
            verifyErr = maxAbsDiff(globalDst, refDst);
            double mismatch = mismatchRate(globalDst, refDst) * 100.0;
            std::cerr << "VERIFY mpi_p14: final_max_diff=" << verifyErr
                      << ", thresh_mismatch_pct=" << std::fixed << std::setprecision(4) << mismatch << "%\n";
        }

        if (cartRank == 0 && iter >= warmup) {
            double totalMs = maxTotal * 1000.0;
            double kernelMs = maxCompute * 1000.0;
            double transferMs = maxTransfer * 1000.0;
            double mps = mp / maxTotal;
            std::cout << "RUN," << (iter - warmup + 1) << ","
                      << std::fixed << std::setprecision(4)
                      << totalMs << "," << kernelMs << "," << transferMs << ","
                      << mps << "," << verifyErr << "\n";
        }
    }

    if (cartRank == 0 && !outPath.empty()) {
        writePGM(outPath, globalDst);
    }

    MPI_Comm_free(&cartComm);
    MPI_Finalize();
    return 0;
}
