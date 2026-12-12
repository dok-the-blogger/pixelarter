#include "image.h"
#include "builtin_palettes.h"
#include <yyjson.h>

#include <charconv>
#include <cstring>
#include <memory>
#include <new>
#include <utility>

namespace pixelart {
namespace {

bool read_palette(yyjson_val* root, std::vector<std::uint32_t>& colors) {
    auto* mode = yyjson_obj_get(root, "palette_mode");
    if (yyjson_equals_str(mode, "builtin")) {
        auto* id = yyjson_obj_get(root, "palette_id");
        return yyjson_is_str(id) &&
               load_builtin({yyjson_get_str(id), yyjson_get_len(id)}, 0, colors);
    }
    if (!yyjson_equals_str(mode, "embedded")) return false;
    auto* list = yyjson_obj_get(root, "palette");
    if (!yyjson_is_arr(list) || yyjson_arr_size(list) == 0) return false;
    colors.reserve(yyjson_arr_size(list));
    std::size_t i, n;
    yyjson_val* value;
    yyjson_arr_foreach(list, i, n, value) {
        if (!yyjson_is_str(value) || yyjson_get_len(value) != 7) return false;
        const char* hex = yyjson_get_str(value);
        if (*hex != '#') return false;
        std::uint32_t rgb = 0;
        const auto parsed = std::from_chars(hex + 1, hex + 7, rgb, 16);
        if (parsed.ec != std::errc{} || parsed.ptr != hex + 7) return false;
        colors.push_back(0xff000000u | rgb);
    }
    return true;
}

} // namespace

void Image::copy_row(std::uint32_t x, std::uint32_t y, std::uint32_t n, unsigned char* out) const {
    const auto factor = scale();
    const auto* row = pixels.data() + std::size_t(y / factor) * width;
    for (std::uint32_t i = 0; i < n; ++i) {
        std::memcpy(out + 4 * i, row + (x + i) / factor, 4);
    }
}

Result decode(std::string_view bytes, Image* destination) try {
    if (bytes.empty() || bytes.size() > max_file_bytes) return Result::unknown_format;
    if (bytes.substr(0, magic.size()) == magic) return decode_v2(bytes, destination);
    if (bytes.size() > 16 * 1024 * 1024) return Result::unknown_format;
    if (bytes.substr(0, 3) == "\xef\xbb\xbf") bytes.remove_prefix(3);
    yyjson_read_err error{};
    // Without YYJSON_READ_INSITU yyjson copies the input before parsing.
    std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> doc(
        yyjson_read_opts(const_cast<char*>(bytes.data()), bytes.size(), 0, nullptr, &error),
        yyjson_doc_free);
    if (!doc) {
        return error.code == YYJSON_READ_ERROR_MEMORY_ALLOCATION ?
                Result::out_of_memory : Result::unknown_format;
    }
    auto* root = yyjson_doc_get_root(doc.get());
    if (!yyjson_equals_str(yyjson_obj_get(root, "format"), "pixelart")) {
        return Result::unknown_format;
    }
    auto* version = yyjson_obj_get(root, "version");
    if (!yyjson_is_uint(version) || yyjson_get_uint(version) != 1 ||
        !yyjson_equals_str(yyjson_obj_get(root, "encoding"), "rows")) return Result::bad_image;

    auto* width = yyjson_obj_get(root, "width");
    auto* height = yyjson_obj_get(root, "height");
    if (!yyjson_is_uint(width) || !yyjson_is_uint(height)) return Result::bad_image;
    const auto w = yyjson_get_uint(width);
    const auto h = yyjson_get_uint(height);
    if (!w || !h || w > max_pixels / h) return Result::bad_image;

    auto* rows = yyjson_obj_get(root, "rows");
    if (!yyjson_is_arr(rows) || yyjson_arr_size(rows) != h) return Result::bad_image;
    std::vector<std::uint32_t> colors;
    if (!read_palette(root, colors)) return Result::bad_image;
    auto* transparent = yyjson_obj_get(root, "transparent_index");
    if (transparent && !yyjson_is_null(transparent)) {
        if (!yyjson_is_uint(transparent) || yyjson_get_uint(transparent) >= colors.size()) {
            return Result::bad_image;
        }
        colors[static_cast<std::size_t>(yyjson_get_uint(transparent))] = 0;
    }

    Image image{static_cast<std::uint32_t>(w), static_cast<std::uint32_t>(h), 2, {}};
    if (destination) image.pixels.reserve(static_cast<std::size_t>(w * h));
    std::size_t y, count;
    yyjson_val* row;
    yyjson_arr_foreach(rows, y, count, row) {
        if (!yyjson_is_arr(row) || yyjson_arr_size(row) != w) return Result::bad_image;
        std::size_t x, length;
        yyjson_val* index;
        yyjson_arr_foreach(row, x, length, index) {
            if (!yyjson_is_uint(index) || yyjson_get_uint(index) >= colors.size()) {
                return Result::bad_image;
            }
            if (destination) image.pixels.push_back(colors[static_cast<std::size_t>(yyjson_get_uint(index))]);
        }
    }
    if (destination) *destination = std::move(image);
    return Result::ok;
} catch (const std::bad_alloc&) {
    return Result::out_of_memory;
}

} // namespace pixelart
