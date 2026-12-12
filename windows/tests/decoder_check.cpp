// Exercise the same decoder and scaled scanlines without requiring WIC or an installed MSI.
#include "image.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

namespace fs = std::filesystem;

static bool check(fs::path path) {
    std::ifstream input(path, std::ios::binary);
    std::string data{std::istreambuf_iterator<char>(input), {}};
    pixelart::Image image;
    const bool probe = pixelart::decode(data, nullptr) == pixelart::Result::ok;
    const bool ok = pixelart::decode(data, &image) == pixelart::Result::ok;
    if (path.extension() == ".invalid") return !probe && !ok;
    if (!probe || !ok) return false;
    std::ifstream reference(path.replace_extension(".bgra"), std::ios::binary);
    std::uint32_t w = 0, h = 0;
    reference.read(reinterpret_cast<char*>(&w), 4);
    reference.read(reinterpret_cast<char*>(&h), 4);
    if (!reference || w != image.width * image.scale() || h != image.height * image.scale())
        return false;
    std::vector<unsigned char> expected(4 * w), row(4 * w);
    for (unsigned y = 0; y < h; ++y) {
        reference.read(reinterpret_cast<char*>(expected.data()), 4 * w);
        image.copy_row(0, y, w, row.data());
        if (!reference || expected != row) return false;
        if (w > 2) {
            image.copy_row(1, y, w - 2, row.data());
            if (std::memcmp(expected.data() + 4, row.data(), 4 * (w - 2))) return false;
        }
    }
    return reference.peek() == std::char_traits<char>::eof();
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    unsigned count = 0;
    for (const auto& entry : fs::directory_iterator(argv[1])) {
        const auto& path = entry.path();
        if (path.extension() != ".pixelart" && path.extension() != ".invalid") continue;
        if (!check(path)) {
            std::cerr << "Failed: " << path << "\n";
            return 1;
        }
        ++count;
    }
    std::cout << count << " native decoder cases passed\n";
    return count ? 0 : 1;
}
