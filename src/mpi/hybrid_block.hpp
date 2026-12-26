#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>
#include <omp.h>

#include "../common/workload.hpp"

// Evaluate independent tiles on each local wavefront. The MPI main thread
// exchanges slab boundaries before and after this OpenMP region.
inline void compute_hybrid_block(
    int row_start, int height, int width, int col_start, int columns, int tile,
    const std::string& a, const std::string& b, sw::Scoring scoring,
    const std::vector<int>& left, std::vector<int>& right,
    std::vector<int>& top,
    int& best, std::uint64_t& best_index, std::uint32_t& checksum)
{
    std::copy_n(left.begin(), height + 1, right.begin());
    if (width == 0)
        return;  // Empty ranks pass the complete boundary on unchanged.

    right[0] = top[width];
    top[0] = left[0];
    const int tile_rows = (height - 1) / tile + 1;
    const int tile_cols = (width - 1) / tile + 1;
    std::vector<int> corners(tile_cols);
    for (int tc = 0; tc < tile_cols; ++tc)
        corners[tc] = top[tc * tile];

    // There are at most min(tile_rows, tile_cols) tiles in any wave.
    const int threads = std::min({omp_get_max_threads(), tile_rows, tile_cols});
    const int row_buffer_size = std::min(tile, width) + 1;
    std::uint32_t strip_sum = 0;

    #pragma omp parallel reduction(+:strip_sum) num_threads(threads) if(threads > 1)
    {
        int thread_best = -1;
        std::uint64_t thread_index = 0;
        std::vector<int> previous(row_buffer_size), current(row_buffer_size);
        for (int wave = 0; wave < tile_rows + tile_cols - 1; ++wave)
        {
            const int first = std::max(0, wave - tile_cols + 1);
            const int last = std::min(wave, tile_rows - 1);
            // The implicit barrier makes the previous wavefront visible.
            #pragma omp for schedule(static)
            for (int tr = first; tr <= last; ++tr)
            {
                const int tc = wave - tr;
                const int local_row = tr * tile;
                const int local_col = tc * tile;
                const int tile_height = std::min(tile, height - local_row);
                const int tile_width = std::min(tile, width - local_col);

                // Tiles in a wave have disjoint row and column slices.
                // Save the lower-left value before overwriting the left border.
                previous[0] = corners[tc];
                corners[tc] = right[local_row + tile_height];
                std::copy_n(top.data() + local_col + 1, tile_width, previous.data() + 1);
                for (int i = 1; i <= tile_height; ++i)
                {
                    const int row = row_start + local_row + i - 1;
                    current[0] = right[local_row + i];
                    for (int j = 1; j <= tile_width; ++j)
                    {
                        const int col = local_col + j - 1;
                        const int substitution = a[row] == b[col]
                            ? scoring.match : scoring.mismatch;
                        const int value = std::max({
                            0, previous[j - 1] + substitution,
                            previous[j] + scoring.gap, current[j - 1] + scoring.gap
                        });
                        current[j] = value;
                        strip_sum += value;
                        const std::uint64_t index =
                            std::uint64_t(row) * columns + col_start + col;
                        if (value > thread_best || (value == thread_best && index < thread_index))
                        {
                            thread_best = value;
                            thread_index = index;
                        }
                    }
                    right[local_row + i] = current[tile_width];
                    previous.swap(current);
                }
                std::copy_n(previous.data() + 1, tile_width, top.data() + local_col + 1);
            }
        }
        #pragma omp critical
        if (thread_best >= 0 &&
            (thread_best > best || (thread_best == best && thread_index < best_index)))
        {
            best = thread_best;
            best_index = thread_index;
        }
    }
    checksum += strip_sum;
    top[0] = left[height];
}
