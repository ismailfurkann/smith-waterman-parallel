
#include <iostream>
#include <string>
#include <algorithm>
#include <cstdint>
#include <vector>
#include <omp.h>

using namespace std;

static uint32_t fmix32(uint32_t x)
{
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    x ^= x >> 16;

    return x;
}

static char seq_char(uint32_t sid, uint32_t k)
{
    return "ACGT"[fmix32(sid ^ (k * 0x9E3779B9u)) >> 30];
}

int main(int argc, char* argv[])
{
    if (argc != 5)
    {
        cerr << "Usage: ./openmp_tiled N M ID TILE_SIZE" << endl;
        return 1;
    }

    int N = stoi(argv[1]);
    int M = stoi(argv[2]);
    uint32_t id = stoul(argv[3]);
    int T = stoi(argv[4]);

    if (N < 1 || M < 1 || T < 1)
    {
        return 1;
    }

    T = min(T, max(N, M));

    uint32_t seed = 1000u * id + 17u;

    int matches[] = {2, 3, 2, 3, 2, 3, 2, 3};
    int mismatches[] = {-3, -3, -2, -4, -4, -3, -3, -4};
    int gaps[] = {-4, -5, -4, -5, -3, -6, -5, -6};

    int match = matches[id % 8];
    int mismatch = mismatches[id % 8];
    int gap = gaps[id % 8];

    string A, B;

    for (int k = 1; k <= N; k++)
    {
        A += seq_char(2 * seed, k);
    }

    for (int k = 1; k <= M; k++)
    {
        B += seq_char(2 * seed + 1, k);
    }

    int tileRows = (N - 1) / T + 1;
    int tileCols = (M - 1) / T + 1;

    // Store only tile borders.
    vector<int> bottom[3];
    vector<int> right[3];

    for (int d = 0; d < 3; d++)
    {
        bottom[d].resize(size_t(tileRows) * T, 0);
        right[d].resize(size_t(tileRows) * T, 0);
    }

    int best = 0;
    int bestI = 1;
    int bestJ = 1;

    uint32_t checksum = 0;

    double start = omp_get_wtime();

    #pragma omp parallel reduction(+:checksum)
    {
        int localBest = 0;
        int localI = 1;
        int localJ = 1;

        vector<int> previous(T + 1, 0);
        vector<int> current(T + 1, 0);

        // Process tiles diagonally.
        for (int d = 0; d <= tileRows + tileCols - 2; d++)
        {
            int first = max(0, d - tileCols + 1);
            int last = min(tileRows - 1, d);

            int cur = d % 3;
            int prev = (d + 2) % 3;
            int older = (d + 1) % 3;

            #pragma omp for schedule(static)
            for (int tr = first; tr <= last; tr++)
            {
                int tc = d - tr;

                int rowStart = tr * T;
                int colStart = tc * T;

                int height = min(T, N - rowStart);
                int width = min(T, M - colStart);

                size_t offset = size_t(tr) * T;

                // Upper-left corner.
                previous[0] = (tr > 0 && tc > 0)
                    ? bottom[older][size_t(tr - 1) * T + T - 1]
                    : 0;

                // Upper border.
                for (int j = 1; j <= width; j++)
                {
                    previous[j] = (tr > 0)
                        ? bottom[prev][size_t(tr - 1) * T + j - 1]
                        : 0;
                }

                // Calculate the tile sequentially.
                for (int i = 1; i <= height; i++)
                {
                    current[0] = (tc > 0)
                        ? right[prev][offset + i - 1]
                        : 0;

                    for (int j = 1; j <= width; j++)
                    {
                        int row = rowStart + i;
                        int col = colStart + j;

                        int score = (A[row - 1] == B[col - 1])
                            ? match : mismatch;

                        int diagonal = previous[j - 1] + score;
                        int up = previous[j] + gap;
                        int left = current[j - 1] + gap;

                        int value = max({0, diagonal, up, left});

                        current[j] = value;
                        checksum += value;

                        if (value > localBest ||
                            (value == localBest &&
                            (row < localI ||
                            (row == localI && col < localJ))))
                        {
                            localBest = value;
                            localI = row;
                            localJ = col;
                        }
                    }

                    // Save right border.
                    right[cur][offset + i - 1] = current[width];

                    swap(previous, current);
                }

                // Save bottom border.
                for (int j = 1; j <= width; j++)
                {
                    bottom[cur][offset + j - 1] = previous[j];
                }
            }
        }

        #pragma omp critical
        {
            if (localBest > best ||
                (localBest == best &&
                (localI < bestI ||
                (localI == bestI && localJ < bestJ))))
            {
                best = localBest;
                bestI = localI;
                bestJ = localJ;
            }
        }
    }

    double elapsed = omp_get_wtime() - start;

    cout << "best=" << best
         << " i=" << bestI
         << " j=" << bestJ
         << " checksum=" << checksum
         << " time=" << elapsed
         << endl;

    return 0;
}
