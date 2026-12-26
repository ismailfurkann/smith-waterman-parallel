#include <iostream>
#include <string>
#include <algorithm>
#include <cstdint>
#include <vector>
#include <omp.h>

#include "../common/arguments.hpp"

using namespace std;

int main(int argc, char* argv[])
{
    if (argc != 5)
    {
        cerr << "Usage: ./openmp_tiled N M ID TILE_SIZE" << endl;
        return 1;
    }

    int N, M, T;
    uint32_t id;
    if (!sw::parse_problem(argv + 1, N, M, id) || !sw::parse_positive(argv[4], T))
    {
        cerr << sw::problem_error << " TILE_SIZE must be a positive int." << endl;
        return 1;
    }

    T = min(T, max(N, M));

    uint32_t seed = 1000u * id + 17u;

    const auto [match, mismatch, gap] = sw::scoring(id);

    string A, B;

    for (int k = 1; k <= N; k++)
    {
        A += sw::seq_char(2 * seed, k);
    }

    for (int k = 1; k <= M; k++)
    {
        B += sw::seq_char(2 * seed + 1, k);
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
