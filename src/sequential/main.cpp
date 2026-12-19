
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
    if (argc != 4)
    {
        cerr << "Usage: ./sequential N M ID" << endl;
        return 1;
    }

    int N = stoi(argv[1]);
    int M = stoi(argv[2]);
    uint32_t id = stoul(argv[3]);

    if (N < 1 || M < 1)
    {
        return 1;
    }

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
