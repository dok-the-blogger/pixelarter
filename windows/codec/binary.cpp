#include "image.h"
#include "builtin_palettes.h"

#include <yyjson.h>
#include <zlib.h>

#include <algorithm>
#include <utility>

namespace pixelart {
namespace {
using Byte = unsigned char;

std::uint32_t le16(const Byte* p) {
    return p[0] | (std::uint32_t(p[1]) << 8);
}
std::uint32_t le32(const Byte* p) {
    return le16(p) | (le16(p + 2) << 16);
}

bool valid_metadata(const Byte* data, std::size_t size) {
    if (!size) return true;
    auto* doc = yyjson_read(reinterpret_cast<const char*>(data), size, 0);
    if (!doc) return false;
    const bool valid = yyjson_is_obj(yyjson_doc_get_root(doc));
    yyjson_doc_free(doc);
    return valid;
}
} // namespace

// All sizes are checked before consuming fields or allocating the frame.
// The caller maps bad_alloc to Result::out_of_memory.
Result decode_v2(std::string_view bytes, Image* destination) {
    if (bytes.size() <= 32 || bytes.size() > max_file_bytes || bytes.substr(0, 4) != magic)
        return Result::bad_image;
    const auto* p = reinterpret_cast<const Byte*>(bytes.data());
    const auto end = bytes.size() - 4;
    const auto method = p[5], layout = p[6], bits = p[7];
    const auto w = le32(p + 8), h = le32(p + 12);
    const auto scale = le16(p + 16), code = le16(p + 18), count = le16(p + 20);
    const auto transparent = le16(p + 22), metadata = le32(p + 24);
    if (p[4] != 2 || method > 1 || layout > 1 || !w || !h || w > max_v2_pixels / h ||
        scale < 2 || !count || metadata > 1024 * 1024 ||
        (transparent != 0xffff && transparent >= count)) return Result::bad_image;
    unsigned required = 1;
    while ((1u << required) < count) ++required;
    if (bits != required || crc32(0, p, static_cast<uInt>(end)) != le32(p + end))
        return Result::bad_image;

    std::size_t pos = 28;
    std::vector<std::uint32_t> colors;
    if (code) {
        if (!load_builtin({}, code, colors) || colors.size() != count) return Result::bad_image;
    } else {
        if (count * 3u > end - pos) return Result::bad_image;
        colors.reserve(count);
        for (unsigned i = 0; i < count; ++i, pos += 3)
            colors.push_back(0xff000000u | (p[pos] << 16) | (p[pos + 1] << 8) | p[pos + 2]);
    }
    if (transparent != 0xffff) colors[transparent] = 0;
    if (metadata >= end - pos || !valid_metadata(p + pos, metadata)) return Result::bad_image;
    pos += metadata;

    const auto total_bits = w * h * bits;
    const auto expected = (total_bits + 7) / 8;
    const Byte* raw = p + pos;
    std::vector<Byte> inflated;
    if (method == 1) {
        inflated.resize(expected);
        uLongf actual = expected;
        uLong used = static_cast<uLong>(end - pos);
        const auto result = uncompress2(inflated.data(), &actual, raw, &used);
        if (result == Z_MEM_ERROR) return Result::out_of_memory;
        if (result != Z_OK || actual != expected || used != end - pos) return Result::bad_image;
        raw = inflated.data();
    } else if (expected != end - pos) {
        return Result::bad_image;
    }
    const auto padding = (8 - total_bits % 8) % 8;
    if (raw[expected - 1] & ((1u << padding) - 1)) return Result::bad_image;

    Image image{w, h, scale, {}};
    if (destination) image.pixels.resize(w * h);
    unsigned cursor = 0, available = 0, buffer = 0;
    const auto tile_w = layout ? 8u : w, tile_h = layout ? 8u : h;
    for (unsigned y0 = 0; y0 < h; y0 += tile_h) {
        for (unsigned x0 = 0; x0 < w; x0 += tile_w) {
            for (unsigned y = y0; y < std::min(y0 + tile_h, h); ++y) {
                for (unsigned x = x0; x < std::min(x0 + tile_w, w); ++x) {
                    while (available < bits) {
                        buffer = (buffer << 8) | raw[cursor++];
                        available += 8;
                    }
                    available -= bits;
                    const auto index = (buffer >> available) & ((1u << bits) - 1);
                    if (index >= count) return Result::bad_image;
                    if (destination) image.pixels[y * w + x] = colors[index];
                }
            }
        }
    }
    if (destination) *destination = std::move(image);
    return Result::ok;
}
} // namespace pixelart
