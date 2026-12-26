#pragma once

#include <cstdint>

namespace sw
{
struct Scoring
{
    int match;
    int mismatch;
    int gap;
};

inline Scoring scoring(std::uint32_t id)
{
    constexpr Scoring preset[] = {
        {2, -3, -4}, {3, -3, -5}, {2, -2, -4}, {3, -4, -5},
        {2, -4, -3}, {3, -3, -6}, {2, -3, -5}, {3, -4, -6}
    };
    return preset[id % 8];
}

// Deterministic generator from the original sequential implementation.
inline char seq_char(std::uint32_t sid, std::uint32_t k)
{
    std::uint32_t x = sid ^ (k * 0x9E3779B9u);
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return "ACGT"[x >> 30];
}
}
