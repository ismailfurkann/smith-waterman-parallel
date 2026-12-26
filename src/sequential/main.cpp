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
        cerr << "Usage: ./sequential N M ID" << endl;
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

    vector<int> previous(M + 1, 0);
    vector<int> current(M + 1, 0);

    int best = 0;
    int bestI = 1;
    int bestJ = 1;

    uint32_t checksum = 0;

    double start = omp_get_wtime();

    for (int i = 1; i <= N; i++)
    {
        for (int j = 1; j <= M; j++)
        {
            int score = (A[i - 1] == B[j - 1])
                        ? match : mismatch;

            int diagonal = previous[j - 1] + score;
            int up = previous[j] + gap;
            int left = current[j - 1] + gap;

            current[j] = max({0, diagonal, up, left});

            checksum += current[j];

            if (current[j] > best)
            {
                best = current[j];
                bestI = i;
                bestJ = j;
            }
        }

        swap(previous, current);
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
