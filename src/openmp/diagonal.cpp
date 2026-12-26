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
    if (argc != 4)
    {
        cerr << "Usage: ./openmp_diagonal N M ID" << endl;
        return 1;
    }

    int N, M;
    uint32_t id;
    if (!sw::parse_problem(argv + 1, N, M, id))
    {
        cerr << sw::problem_error << endl;
        return 1;
    }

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

    vector<int> diagonals[3];

    for (int d = 0; d < 3; d++)
    {
        diagonals[d].resize(N + 1, 0);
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

        for (int d = 2; d <= N + M; d++)
        {
            int first = max(1, d - M);
            int last = min(N, d - 1);

            int current = d % 3;
            int previous = (d - 1) % 3;
            int older = (d - 2) % 3;

            #pragma omp for schedule(static)
            for (int i = first; i <= last; i++)
            {
                int j = d - i;

                int score = (A[i - 1] == B[j - 1])
                            ? match : mismatch;

                int diagonal = (
                    i > 1 && j > 1
                    ? diagonals[older][i - 1] : 0
                ) + score;

                int up = (
                    i > 1
                    ? diagonals[previous][i - 1] : 0
                ) + gap;

                int left = (
                    j > 1
                    ? diagonals[previous][i] : 0
                ) + gap;

                int value = max({0, diagonal, up, left});

                diagonals[current][i] = value;

                checksum += value;

                if (value > localBest ||
                    (value == localBest &&
                    (i < localI ||
                    (i == localI && j < localJ))))
                {
                    localBest = value;
                    localI = i;
                    localJ = j;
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
