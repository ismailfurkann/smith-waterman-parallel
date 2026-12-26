#include "../common/arguments.hpp"
#include "common.cuh"

namespace
{
using namespace sw::gpu;

constexpr int block_size = 256;

__global__ void cell_wave(const char* a, const char* b, int columns, sw::Scoring scoring,
                          int diagonal, int first, int count, std::size_t stride,
                          int* diagonals, Partial* partials)
{
    const int offset = blockIdx.x * block_size + threadIdx.x;
    __shared__ Partial scratch[block_size];
    Partial local{};
    if (offset < count)
    {
        const int i = first + offset;
        const int j = diagonal - i;
        const auto current = (diagonal % 3) * stride;
        const auto previous = ((diagonal - 1) % 3) * stride;
        const auto older = ((diagonal - 2) % 3) * stride;
        const int substitution = a[i - 1] == b[j - 1] ? scoring.match : scoring.mismatch;
        const int from_corner = i > 1 && j > 1 ? diagonals[older + i - 1] : 0;
        const int from_top = i > 1 ? diagonals[previous + i - 1] : 0;
        const int from_left = j > 1 ? diagonals[previous + i] : 0;
        const int value = max(0, max(from_corner + substitution,
                                     max(from_top + scoring.gap, from_left + scoring.gap)));
        diagonals[current + i] = value;
        local = {std::uint64_t(i - 1) * columns + (j - 1), value,
                 static_cast<std::uint32_t>(value)};
    }

    reduce_block<block_size>(scratch, local);
    // Each block owns one accumulator. Launch order protects it across waves.
    if (threadIdx.x == 0)
        merge(partials[blockIdx.x], scratch[0]);
}

void run(int n, int m, std::uint32_t id)
{
    const auto seed = 1000u * id + 17u;
    const auto scoring = sw::scoring(id);
    const auto stride = static_cast<std::size_t>(n) + 1;
    const int blocks = (std::min(n, m) - 1) / block_size + 1;

    DeviceBuffer<char> a(n), b(m);
    DeviceBuffer<int> diagonals(3 * stride);
    DeviceBuffer<Partial> partials(blocks);
    DeviceBuffer<Alignment> alignment(1);
    upload_sequence(a.data, n, 2 * seed);
    upload_sequence(b.data, m, 2 * seed + 1);
    check(cudaMemset(partials.data, 0, blocks * sizeof(Partial)));

    Timer timer;
    timer.start();
    for (int diagonal = 2; diagonal <= n + m; ++diagonal)
    {
        const int first = std::max(1, diagonal - m);
        const int last = std::min(n, diagonal - 1);
        const int count = last - first + 1;
        cell_wave<<<(count - 1) / block_size + 1, block_size>>>(
            a.data, b.data, m, scoring, diagonal, first, count, stride, diagonals.data, partials.data);
        check(cudaGetLastError());
    }
    print_alignment(partials, blocks, m, alignment, timer);
}
}

int main(int argc, char* argv[])
{
    if (argc != 4)
    {
        std::cerr << "Usage: " << argv[0] << " N M ID\n";
        return 1;
    }

    int n, m;
    std::uint32_t id;
    if (!sw::parse_problem(argv + 1, n, m, id))
    {
        std::cerr << sw::problem_error << '\n';
        return 1;
    }

    try
    {
        run(n, m, id);
    }
    catch (const std::exception& error)
    {
        std::cerr << argv[0] << ": " << error.what() << '\n';
        return 1;
    }
}
