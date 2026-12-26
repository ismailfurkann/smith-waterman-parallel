#include "../common/arguments.hpp"
#include "common.cuh"

namespace
{
using namespace sw::gpu;

#ifdef SW_CUDA_CACHE_SEQUENCES
constexpr bool cache_sequences = true;
#else
constexpr bool cache_sequences = false;
#endif

template<int Tile, bool CacheSequences>
__global__ void tile_wave(const char* a, const char* b, int n, int m,
                          sw::Scoring scoring, int wave, int first,
                          std::size_t border_stride, int* bottom, int* right,
                          Partial* row_results)
{
    const int lane = threadIdx.x;
    const int tr = first + blockIdx.x;
    const int tc = wave - tr;
    const int row = tr * Tile;
    const int col = tc * Tile;
    const int height = min(Tile, n - row);
    const int width = min(Tile, m - col);
    const auto slot = std::size_t(tr) * Tile;
    const auto current = (wave % 3) * border_stride + slot;
    const auto previous = ((wave + 2) % 3) * border_stride + slot;
    const auto older = ((wave + 1) % 3) * border_stride + slot;

    __shared__ int tile[Tile + 1][Tile + 1];
    __shared__ Partial partial[Tile];
    __shared__ char cached_b[Tile];
    char cached_a = 0;
    if constexpr (CacheSequences)
    {
        // Stage B once per tile and keep each lane's A character in a register.
        // The border setup barrier also makes cached B visible to the block.
        if (lane < height)
            cached_a = a[row + lane];
        if (lane < width)
            cached_b[lane] = b[col + lane];
    }
    if (lane == 0)
        tile[0][0] = tr > 0 && tc > 0 ? bottom[older - 1] : 0;
    if (lane < width)
        tile[0][lane + 1] = tr > 0 ? bottom[previous - Tile + lane] : 0;
    if (lane < height)
        tile[lane + 1][0] = tc > 0 ? right[previous + lane] : 0;
    __syncthreads();

    Partial local{};
    // Each lane owns one row inside the tile. Synchronize between diagonals.
    for (int diagonal = 2; diagonal <= height + width; ++diagonal)
    {
        const int i = lane + 1;
        const int j = diagonal - i;
        if (i <= height && j >= 1 && j <= width)
        {
            const char row_character = CacheSequences ? cached_a : a[row + i - 1];
            const char column_character = CacheSequences ? cached_b[j - 1] : b[col + j - 1];
            const int substitution = row_character == column_character ? scoring.match : scoring.mismatch;
            const int value = max(0, max(tile[i - 1][j - 1] + substitution,
                max(tile[i - 1][j] + scoring.gap, tile[i][j - 1] + scoring.gap)));
            tile[i][j] = value;
            const auto index = std::uint64_t(row + i - 1) * m + col + j - 1;
            merge(local, {index, value, static_cast<std::uint32_t>(value)});
        }
        __syncthreads();
    }

    if (lane < width)
        bottom[current + lane] = tile[height][lane + 1];
    if (lane < height)
        right[current + lane] = tile[lane + 1][width];

    reduce_block<Tile>(partial, local);
    // A tile row appears at most once in a wave and owns its accumulator.
    if (lane == 0)
        merge(row_results[tr], partial[0]);
}

template<int Tile>
void run(int n, int m, std::uint32_t id)
{
    const auto seed = 1000u * id + 17u;
    const int tile_rows = (n - 1) / Tile + 1;
    const int tile_cols = (m - 1) / Tile + 1;
    const auto slots = std::size_t(tile_rows) * Tile;
    const auto scoring = sw::scoring(id);

    DeviceBuffer<char> device_a(n), device_b(m);
    DeviceBuffer<int> bottom(3 * slots), right(3 * slots);
    DeviceBuffer<Partial> row_results(tile_rows);
    DeviceBuffer<Alignment> alignment(1);
    upload_sequence(device_a.data, n, 2 * seed);
    upload_sequence(device_b.data, m, 2 * seed + 1);
    check(cudaMemset(row_results.data, 0, tile_rows * sizeof(Partial)));

    Timer timer;
    timer.start();
    // Launch one kernel per tile diagonal, in order on the same CUDA stream.
    for (int wave = 0; wave < tile_rows + tile_cols - 1; ++wave)
    {
        const int first = std::max(0, wave - tile_cols + 1);
        const int last = std::min(wave, tile_rows - 1);
        tile_wave<Tile, cache_sequences><<<last - first + 1, Tile>>>(
            device_a.data, device_b.data, n, m, scoring, wave, first,
            slots, bottom.data, right.data, row_results.data);
        check(cudaGetLastError());
    }
    print_alignment(row_results, tile_rows, m, alignment, timer);
}
}

int main(int argc, char* argv[])
{
    if (argc != 5)
    {
        std::cerr << "Usage: " << argv[0] << " N M ID TILE_SIZE (32 or 64)\n";
        return 1;
    }

    int n, m, tile;
    std::uint32_t id;
    if (!sw::parse_problem(argv + 1, n, m, id) ||
        !sw::parse_positive(argv[4], tile) || (tile != 32 && tile != 64))
    {
        std::cerr << sw::problem_error << " TILE_SIZE must be 32 or 64.\n";
        return 1;
    }
    try
    {
        if (tile == 32)
            run<32>(n, m, id);
        else
            run<64>(n, m, id);
    }
    catch (const std::exception& error)
    {
        std::cerr << argv[0] << ": " << error.what() << '\n';
        return 1;
    }
}
