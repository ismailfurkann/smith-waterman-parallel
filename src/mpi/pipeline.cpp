#include <mpi.h>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <limits>

#include "../common/arguments.hpp"

#ifdef SW_HYBRID
#include "hybrid_block.hpp"
#endif

using namespace std;

int main(int argc, char* argv[])
{
#ifdef SW_HYBRID
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    const int expectedArgs = 6;
#else
    MPI_Init(&argc, &argv);
    const int expectedArgs = 5;
#endif

    int rank, size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

#ifdef SW_HYBRID
    int threadSupport;
    MPI_Allreduce(&provided, &threadSupport, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (threadSupport < MPI_THREAD_FUNNELED)
    {
        if (rank == 0)
            cerr << "MPI_THREAD_FUNNELED support is required." << endl;
        MPI_Finalize();
        return 1;
    }
#endif

    int N = 0, M = 0, Bh = 0;
    uint32_t id = 0;
    int locallyValid = argc == expectedArgs && sw::parse_problem(argv + 1, N, M, id) &&
        sw::parse_positive(argv[4], Bh);
#ifdef SW_HYBRID
    int tile = 0;
    locallyValid = locallyValid && sw::parse_positive(argv[5], tile);
#endif
    int valid;
    MPI_Allreduce(&locallyValid, &valid, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if (!valid)
    {
        if (rank == 0)
        {
            cerr << "Usage: " << argv[0] << " N M ID BLOCK_HEIGHT";
#ifdef SW_HYBRID
            cerr << " TILE_SIZE";
#endif
            cerr << '\n' << sw::problem_error << " BLOCK_HEIGHT";
#ifdef SW_HYBRID
            cerr << " and TILE_SIZE must be positive ints.";
#else
            cerr << " must be a positive int.";
#endif
            cerr << endl;
        }

        MPI_Finalize();
        return 1;
    }

    Bh = min(Bh, N);

    uint32_t seed = 1000u * id + 17u;

    const auto scoring = sw::scoring(id);
#ifndef SW_HYBRID
    const auto [match, mismatch, gap] = scoring;
#endif

    // Distribute columns among processes.
    int base = M / size;
    int remainder = M % size;

    int width = base + (rank < remainder ? 1 : 0);
    int colStart = rank * base + min(rank, remainder);

    string A, B;

    for (int k = 1; k <= N; k++)
    {
        A += sw::seq_char(2 * seed, k);
    }

    for (int k = 1; k <= width; k++)
    {
        B += sw::seq_char(2 * seed + 1, colStart + k);
    }

    vector<int> previous(width + 1, 0);
#ifndef SW_HYBRID
    vector<int> current(width + 1, 0);
#endif

    vector<int> leftBorder(Bh + 1, 0);
    vector<int> rightBorder(Bh + 1, 0);

    int localBest = -1;
    uint64_t localIndex = numeric_limits<uint64_t>::max();

    uint32_t checksum = 0;

    MPI_Barrier(MPI_COMM_WORLD);

    double start = MPI_Wtime();

    for (int rowStart = 0; rowStart < N; )
    {
        int height = min(Bh, N - rowStart);

        // Receive the left boundary.
        if (rank > 0)
        {
            MPI_Recv(leftBorder.data(), height + 1, MPI_INT,
                     rank - 1, 0, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);
        }

#ifdef SW_HYBRID
        compute_hybrid_block(rowStart, height, width, colStart, M, tile,
                             A, B, scoring, leftBorder, rightBorder,
                             previous, localBest, localIndex, checksum);
#else
        previous[0] = leftBorder[0];
        rightBorder[0] = previous[width];

        // Calculate the block sequentially.
        for (int i = 1; i <= height; i++)
        {
            current[0] = leftBorder[i];

            for (int j = 1; j <= width; j++)
            {
                int row = rowStart + i;
                int col = colStart + j;

                int score = (A[row - 1] == B[j - 1])
                    ? match : mismatch;

                int diagonal = previous[j - 1] + score;
                int up = previous[j] + gap;
                int left = current[j - 1] + gap;

                int value = max({0, diagonal, up, left});

                current[j] = value;
                checksum += value;

                uint64_t index =
                    uint64_t(row - 1) * M + col - 1;

                if (value > localBest ||
                    (value == localBest && index < localIndex))
                {
                    localBest = value;
                    localIndex = index;
                }
            }

            rightBorder[i] = current[width];

            swap(previous, current);
        }

#endif
        // Send the right boundary.
        if (rank < size - 1)
        {
            MPI_Send(rightBorder.data(), height + 1, MPI_INT,
                     rank + 1, 0, MPI_COMM_WORLD);
        }

        rowStart += height;
    }

    int best;

    MPI_Allreduce(&localBest, &best, 1, MPI_INT,
                  MPI_MAX, MPI_COMM_WORLD);

    uint64_t candidate =
        (localBest == best)
        ? localIndex
        : numeric_limits<uint64_t>::max();

    uint64_t bestIndex;

    MPI_Reduce(&candidate, &bestIndex, 1, MPI_UINT64_T,
               MPI_MIN, 0, MPI_COMM_WORLD);

    uint64_t localSum = checksum;
    uint64_t globalSum = 0;

    MPI_Reduce(&localSum, &globalSum, 1, MPI_UINT64_T,
               MPI_SUM, 0, MPI_COMM_WORLD);

    double localTime = MPI_Wtime() - start;
    double elapsed;

    MPI_Reduce(&localTime, &elapsed, 1, MPI_DOUBLE,
               MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0)
    {
        uint64_t bestI = bestIndex / M + 1;
        uint64_t bestJ = bestIndex % M + 1;

        cout << "best=" << best
             << " i=" << bestI
             << " j=" << bestJ
             << " checksum=" << uint32_t(globalSum)
             << " time=" << elapsed
             << endl;
    }

    MPI_Finalize();

    return 0;
}
