#pragma once

#include <algorithm>
#include <charconv>
#include <cstring>
#include <limits>

#include "workload.hpp"

namespace sw
{
template<class Integer>
bool parse_decimal(const char* text, Integer& value)
{
    if (*text < '0' || *text > '9')
        return false;

    const char* end = text + std::strlen(text);
    const auto result = std::from_chars(text, end, value);
    return result.ec == std::errc{} && result.ptr == end;
}

inline bool parse_positive(const char* text, int& value)
{
    return parse_decimal(text, value) && value > 0;
}

inline bool parse_problem(char* const* args, int& n, int& m, std::uint32_t& id)
{
    if (!parse_positive(args[0], n) || !parse_positive(args[1], m) ||
        !parse_decimal(args[2], id))
        return false;

    // Keep diagonal loop increments and positive DP scores in range.
    constexpr int limit = std::numeric_limits<int>::max();
    return n <= limit - 1 - m && std::min(n, m) <= limit / scoring(id).match;
}

inline constexpr char problem_error[] =
    "N and M must be positive, N + M and scores must fit the supported int range, "
    "and ID must be an unsigned 32-bit decimal.";
}
