#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

namespace pixelart {

inline constexpr std::size_t max_file_bytes = 16 * 1024 * 1024;
inline constexpr std::uint32_t max_pixels = 4 * 1024 * 1024;

struct Image {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    // Little-endian BGRA, including a zero RGB value for fully transparent pixels.
    std::vector<std::uint32_t> pixels;
};

enum class Result { ok, unknown_format, bad_image, out_of_memory };

// A null destination checks the same document without allocating the output frame.
Result decode(std::string_view bytes, Image* destination);

} // namespace pixelart
