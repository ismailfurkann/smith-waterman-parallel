#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

#include "../common/workload.hpp"

namespace sw::gpu
{
struct Partial
{
    std::uint64_t index;
    int score;
    std::uint32_t checksum;
};

struct Alignment
{
    int score;
    int row;
    int column;
    std::uint32_t checksum;
};

__device__ inline void merge(Partial& target, const Partial& source)
{
    target.checksum += source.checksum;
    if (source.score > target.score ||
        (source.score == target.score && source.index < target.index))
    {
        target.score = source.score;
        target.index = source.index;
    }
}

template<int Threads>
__device__ void reduce_block(Partial* scratch, Partial local)
{
    const int lane = threadIdx.x;
    scratch[lane] = local;
    __syncthreads();
    for (int stride = Threads / 2; stride > 0; stride /= 2)
    {
        if (lane < stride)
            merge(scratch[lane], scratch[lane + stride]);
        __syncthreads();
    }
}

template<int Threads>
__global__ void finish_alignment(const Partial* partials, int count, int columns,
                                 Alignment* alignment)
{
    __shared__ Partial scratch[Threads];
    Partial local{};
    for (std::size_t i = threadIdx.x; i < static_cast<std::size_t>(count); i += Threads)
        merge(local, partials[i]);

    reduce_block<Threads>(scratch, local);
    if (threadIdx.x == 0)
    {
        const Partial best = scratch[0];
        *alignment = {best.score, static_cast<int>(best.index / columns) + 1,
                      static_cast<int>(best.index % columns) + 1, best.checksum};
    }
}

inline void check(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

template<class T>
class DeviceBuffer
{
public:
    explicit DeviceBuffer(std::size_t count)
    {
        check(cudaMalloc(&data, count * sizeof(T)));
    }

    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* data = nullptr;
};

inline void upload_sequence(char* device, int length, std::uint32_t stream)
{
    std::string sequence(length, ' ');
    for (int i = 0; i < length; ++i)
        sequence[i] = seq_char(stream, i + 1);
    check(cudaMemcpy(device, sequence.data(), length, cudaMemcpyHostToDevice));
}

class Event
{
public:
    Event() { check(cudaEventCreate(&handle)); }
    ~Event() { cudaEventDestroy(handle); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;

    cudaEvent_t handle{};
};

class Timer
{
public:
    void start() { check(cudaEventRecord(begin.handle)); }

    double seconds()
    {
        check(cudaEventRecord(end.handle));
        check(cudaEventSynchronize(end.handle));
        float milliseconds = 0;
        check(cudaEventElapsedTime(&milliseconds, begin.handle, end.handle));
        return milliseconds / 1000.0;
    }

private:
    Event begin, end;
};

inline void print_alignment(const DeviceBuffer<Partial>& partials, int count, int columns,
                            const DeviceBuffer<Alignment>& device_alignment, Timer& timer)
{
    finish_alignment<256><<<1, 256>>>(partials.data, count, columns, device_alignment.data);
    check(cudaGetLastError());
    const double elapsed = timer.seconds();

    Alignment alignment;
    check(cudaMemcpy(&alignment, device_alignment.data, sizeof(alignment), cudaMemcpyDeviceToHost));
    std::cout << "best=" << alignment.score << " i=" << alignment.row
              << " j=" << alignment.column << " checksum=" << alignment.checksum
              << " time=" << elapsed << '\n';
}
}
