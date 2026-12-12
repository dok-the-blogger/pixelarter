#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

namespace pixelart {

inline constexpr std::size_t max_file_bytes = 36 * 1024 * 1024;
inline constexpr std::uint32_t max_pixels = 4 * 1024 * 1024;

inline constexpr std::uint32_t max_v2_pixels = 16 * 1024 * 1024;
inline constexpr std::uint32_t max_display_pixels = 64 * 1024 * 1024;
inline constexpr std::string_view magic = "PXAR";

struct Image {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t pixel_size = 2;
    // Little-endian BGRA, including a zero RGB value for fully transparent pixels.
    std::vector<std::uint32_t> pixels;

    // WIC clients may allocate the entire BGRA frame. Keep huge previews at native size.
    std::uint32_t scale() const {
        return std::uint64_t(width) * height * pixel_size * pixel_size <= max_display_pixels
                   ? pixel_size : 1;
    }
    void copy_row(std::uint32_t x, std::uint32_t y, std::uint32_t n, unsigned char* out) const;
};

enum class Result { ok, unknown_format, bad_image, out_of_memory };

// A null destination checks the same document without allocating the output frame.
Result decode(std::string_view bytes, Image* destination);
Result decode_v2(std::string_view bytes, Image* destination);

} // namespace pixelart
