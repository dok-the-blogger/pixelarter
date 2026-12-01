#include <windows.h>
#include <shobjidl.h>
#include <shlobj.h>
#include <wincodec.h>
#include <wrl/client.h>

#include "ids.h"
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;
namespace fs = std::filesystem;

static void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

static void check(HRESULT hr, const char* call) {
    if (FAILED(hr)) {
        std::cerr << call << ": HRESULT 0x" << std::hex << static_cast<unsigned long>(hr) << "\n";
        throw std::runtime_error(call);
    }
}

static void probe(IWICImagingFactory* factory, const fs::path& path, bool supported) {
    ComPtr<IWICStream> stream;
    check(factory->CreateStream(&stream), "CreateStream");
    check(stream->InitializeFromFilename(path.c_str(), GENERIC_READ), "InitializeFromFilename");
    ComPtr<IWICBitmapDecoder> decoder;
    check(CoCreateInstance(CLSID_PixelArtDecoder, nullptr, CLSCTX_INPROC_SERVER,
                           IID_PPV_ARGS(&decoder)), "CoCreateInstance PixelArtCodec");
    LARGE_INTEGER offset{};
    offset.QuadPart = 2;
    check(stream->Seek(offset, STREAM_SEEK_SET, nullptr), "set position");
    DWORD flags = 0;
    check(decoder->QueryCapability(stream.Get(), &flags), "QueryCapability");
    ULARGE_INTEGER after{};
    check(stream->Seek({}, STREAM_SEEK_CUR, &after), "get position");
    require(after.QuadPart == 2, "QueryCapability changed the stream position");
    require(bool(flags & WICBitmapDecoderCapabilityCanDecodeAllImages) == supported, "incorrect capability");
    if (!supported) require(FAILED(decoder->Initialize(stream.Get(), WICDecodeMetadataCacheOnLoad)), "accepted invalid stream");
}

static void pixels(IWICImagingFactory* factory, const fs::path& path) {
    probe(factory, path, true);
    ComPtr<IWICBitmapDecoder> decoder;
    check(factory->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnLoad,
                                             &decoder), "automatic WIC discovery");
    GUID container{};
    check(decoder->GetContainerFormat(&container), "GetContainerFormat");
    require(container == GUID_ContainerFormatPixelArt, "wrong decoder selected");
    ComPtr<IWICBitmapDecoderInfo> info;
    check(decoder->GetDecoderInfo(&info), "GetDecoderInfo");
    UINT count = 0;
    check(decoder->GetFrameCount(&count), "GetFrameCount");
    require(count == 1, "expected one frame");
    ComPtr<IWICBitmapFrameDecode> frame;
    check(decoder->GetFrame(0, &frame), "GetFrame");
    decoder.Reset(); // the returned frame must own its pixels
    GUID format{};
    check(frame->GetPixelFormat(&format), "GetPixelFormat");
    require(format == GUID_WICPixelFormat32bppBGRA, "expected BGRA");
    UINT width = 0, height = 0, ref_width = 0, ref_height = 0;
    check(frame->GetSize(&width, &height), "GetSize");
    auto reference = path;
    std::ifstream file(reference.replace_extension(".bgra"), std::ios::binary);
    file.read(reinterpret_cast<char*>(&ref_width), 4);
    file.read(reinterpret_cast<char*>(&ref_height), 4);
    require(file.good() && width == ref_width && height == ref_height, "logical dimensions differ");
    std::vector<BYTE> expected(width * height * 4), actual(expected.size());
    file.read(reinterpret_cast<char*>(expected.data()), static_cast<std::streamsize>(expected.size()));
    require(file.good(), "missing reference pixels");
    check(frame->CopyPixels(nullptr, width * 4, static_cast<UINT>(actual.size()), actual.data()), "CopyPixels");
    require(actual == expected, "BGRA differs from the reference");
    WICRect rect{1, 0, 1, static_cast<INT>(height)};
    std::vector<BYTE> cropped(8 * height, 0xa5);
    check(frame->CopyPixels(&rect, 8, static_cast<UINT>(cropped.size()), cropped.data()), "partial CopyPixels");
    for (UINT y = 0; y < height; ++y) {
        require(memcmp(cropped.data() + y * 8, expected.data() + (y * width + 1) * 4, 4) == 0,
                "wrong partial scanline");
        require(cropped[y * 8 + 4] == 0xa5, "overwrote row padding");
    }
}

static void shell_thumbnail(const fs::path& path) {
    ComPtr<IShellItemImageFactory> item;
    check(SHCreateItemFromParsingName(path.c_str(), nullptr, IID_PPV_ARGS(&item)), "Shell parsing");
    HBITMAP bitmap = nullptr;
    check(item->GetImage({128, 128}, SIIGBF_THUMBNAILONLY, &bitmap), "Shell thumbnail-only extraction");
    BITMAP dimensions{};
    require(GetObjectW(bitmap, sizeof(dimensions), &dimensions) != 0, "GetObject");
    const int w = dimensions.bmWidth, h = dimensions.bmHeight;
    require(w > 1 && h > 0, "thumbnail is empty");
    BITMAPINFO info{};
    info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    info.bmiHeader.biWidth = w;
    info.bmiHeader.biHeight = -h;
    info.bmiHeader.biPlanes = 1;
    info.bmiHeader.biBitCount = 32;
    info.bmiHeader.biCompression = BI_RGB;
    std::vector<std::uint32_t> rgba(std::size_t(w) * h);
    HDC dc = CreateCompatibleDC(nullptr);
    int lines = GetDIBits(dc, bitmap, 0, h, rgba.data(), &info, DIB_RGB_COLORS);
    DeleteDC(dc);
    DeleteObject(bitmap);
    require(lines == h, "could not read the Shell bitmap");
    const auto row = std::size_t(h / 2) * w;
    require((rgba[row + w / 4] & 0xffffff) == 0xff0000 &&
            (rgba[row + 3 * w / 4] & 0xffffff) == 0x00ff00, "Shell did not return the red/green image");
    std::cout << "Shell thumbnail " << w << "x" << h << ", both source colors verified\n";
}

int wmain(int argc, wchar_t** argv) {
    if (argc != 2) return 2;
    if (FAILED(CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED))) return 1;
    int result = 0;
    try {
        ComPtr<IWICImagingFactory> factory;
        check(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory)),
              "Create WIC factory");
        if (std::wstring(argv[1]) == L"--removed") {
            ComPtr<IWICBitmapDecoder> decoder;
            require(CoCreateInstance(CLSID_PixelArtDecoder, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&decoder))
                    == REGDB_E_CLASSNOTREG, "decoder still registered after uninstall");
        } else {
            const auto dir = fs::absolute(argv[1]);
            for (const auto& entry : fs::directory_iterator(dir)) {
                auto path = entry.path();
                if (path.extension() == L".pixelart") {
                    pixels(factory.Get(), path);
                    std::wcout << L"Pixels verified: " << path.filename().c_str() << L"\n";
                } else if (path.extension() == L".invalid") {
                    probe(factory.Get(), path, false);
                    ComPtr<IWICBitmapDecoder> decoder;
                    require(FAILED(factory->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ,
                            WICDecodeMetadataCacheOnLoad, &decoder)), "WIC accepted an invalid document");
                }
            }
            shell_thumbnail(dir / L"shell.pixelart");
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        result = 1;
    }
    CoUninitialize();
    return result;
}
