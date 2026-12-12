#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>

#include "ids.h"
#include "image.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <mutex>
#include <new>
#include <string>
#include <utility>

namespace {
using Microsoft::WRL::ComPtr;
std::atomic<long> module_refs{0};

template<class Interface>
class ComObject : public Interface {
public:
    ComObject() { ++module_refs; }

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID iid, void** result) override {
        if (!result) return E_POINTER;
        *result = nullptr;
        if (iid != IID_IUnknown && iid != __uuidof(Interface)) return E_NOINTERFACE;
        *result = static_cast<Interface*>(this);
        AddRef();
        return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }
    ULONG STDMETHODCALLTYPE Release() override {
        const auto count = --refs_;
        if (count == 0) delete this;
        return count;
    }
protected:
    virtual ~ComObject() { --module_refs; }
private:
    std::atomic<ULONG> refs_{1};
};

HRESULT imaging_factory(IWICImagingFactory** result) {
    return CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                            IID_PPV_ARGS(result));
}

HRESULT read_image(IStream* stream, pixelart::Image* image) try {
    HRESULT hr = stream->Seek({}, STREAM_SEEK_SET, nullptr);
    if (FAILED(hr)) return hr;
    STATSTG stat{};
    if (SUCCEEDED(stream->Stat(&stat, STATFLAG_NONAME)) &&
        stat.cbSize.QuadPart > pixelart::max_file_bytes) return WINCODEC_ERR_UNKNOWNIMAGEFORMAT;
    std::string bytes;
    std::array<char, 16384> block;
    for (;;) {
        ULONG count = 0;
        hr = stream->Read(block.data(), static_cast<ULONG>(block.size()), &count);
        if (FAILED(hr)) return hr;
        if (count > block.size() || count > pixelart::max_file_bytes - bytes.size()) {
            return WINCODEC_ERR_UNKNOWNIMAGEFORMAT;
        }
        if (bytes.empty() && count >= 3) {
            std::string_view prefix(block.data(), count);
            if (prefix.substr(0, 3) == "\xef\xbb\xbf") prefix.remove_prefix(3);
            const auto start = prefix.find_first_not_of(" \t\r\n");
            if (start != prefix.npos && prefix[start] != '{' &&
                prefix.substr(0, pixelart::magic.size()) != pixelart::magic.substr(0, prefix.size())) {
                return WINCODEC_ERR_UNKNOWNIMAGEFORMAT;
            }
        }
        bytes.append(block.data(), count);
        if (!count || hr == S_FALSE) break;
    }
    switch (pixelart::decode(bytes, image)) {
        case pixelart::Result::ok: return S_OK;
        case pixelart::Result::unknown_format: return WINCODEC_ERR_UNKNOWNIMAGEFORMAT;
        case pixelart::Result::out_of_memory: return E_OUTOFMEMORY;
        default: return WINCODEC_ERR_BADIMAGE;
    }
} catch (const std::bad_alloc&) {
    return E_OUTOFMEMORY;
}

HRESULT no_metadata(IWICMetadataQueryReader** result) {
    if (!result) return E_POINTER;
    *result = nullptr;
    return WINCODEC_ERR_UNSUPPORTEDOPERATION;
}

HRESULT no_profiles(UINT* count) {
    if (!count) return E_POINTER;
    *count = 0;
    return S_OK;
}

class Frame final : public ComObject<IWICBitmapFrameDecode> {
public:
    explicit Frame(pixelart::Image image) : image_(std::move(image)) {}

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID iid, void** result) override {
        if (iid != IID_IWICBitmapSource) return ComObject::QueryInterface(iid, result);
        if (!result) return E_POINTER;
        *result = static_cast<IWICBitmapSource*>(this);
        AddRef();
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetSize(UINT* width, UINT* height) override {
        if (!width || !height) return E_POINTER;
        *width = image_.width * image_.scale();
        *height = image_.height * image_.scale();
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetPixelFormat(WICPixelFormatGUID* format) override {
        if (!format) return E_POINTER;
        *format = GUID_WICPixelFormat32bppBGRA;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetResolution(double* x, double* y) override {
        if (!x || !y) return E_POINTER;
        *x = *y = 96.0;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE CopyPalette(IWICPalette*) override { return WINCODEC_ERR_PALETTEUNAVAILABLE; }

    HRESULT STDMETHODCALLTYPE CopyPixels(const WICRect* rect, UINT stride, UINT size, BYTE* buffer) override {
        if (!buffer) return E_POINTER;
        const int width = int(image_.width * image_.scale()), height = int(image_.height * image_.scale());
        const WICRect area = rect ? *rect : WICRect{0, 0, width, height};
        if (area.X < 0 || area.Y < 0 || area.Width <= 0 || area.Height <= 0 ||
            area.X > width - area.Width || area.Y > height - area.Height) return E_INVALIDARG;
        const UINT row_bytes = static_cast<UINT>(area.Width) * 4;
        if (stride < row_bytes) return E_INVALIDARG;
        if (std::uint64_t(stride) * (area.Height - 1) + row_bytes > size) {
            return WINCODEC_ERR_INSUFFICIENTBUFFER;
        }
        for (int y = 0; y < area.Height; ++y) {
            image_.copy_row(area.X, area.Y + y, area.Width, buffer + std::size_t(y) * stride);
        }
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetMetadataQueryReader(IWICMetadataQueryReader** out) override { return no_metadata(out); }
    HRESULT STDMETHODCALLTYPE GetColorContexts(UINT, IWICColorContext**, UINT* count) override { return no_profiles(count); }
    HRESULT STDMETHODCALLTYPE GetThumbnail(IWICBitmapSource** result) override {
        if (!result) return E_POINTER;
        *result = nullptr;
        const UINT longest = std::max(image_.width, image_.height);
        const auto scaled = [longest](UINT n) -> UINT {
            constexpr UINT extent = 256;
            if (longest <= extent) return n * (extent / longest);
            return std::max(1u, static_cast<UINT>(std::uint64_t(n) * extent / longest));
        };
        const UINT w = scaled(image_.width), h = scaled(image_.height);
        if (w == image_.width * image_.scale() && h == image_.height * image_.scale()) return QueryInterface(IID_PPV_ARGS(result));
        ComPtr<IWICImagingFactory> factory;
        HRESULT hr = imaging_factory(&factory);
        if (FAILED(hr)) return hr;
        ComPtr<IWICBitmapScaler> scaler;
        hr = factory->CreateBitmapScaler(&scaler);
        if (FAILED(hr)) return hr;
        hr = scaler->Initialize(this, w, h, WICBitmapInterpolationModeNearestNeighbor);
        if (FAILED(hr)) return hr;
        *result = scaler.Detach();
        return S_OK;
    }
private:
    const pixelart::Image image_;
};

class Decoder final : public ComObject<IWICBitmapDecoder> {
public:
    HRESULT STDMETHODCALLTYPE QueryCapability(IStream* stream, DWORD* flags) override {
        if (!stream || !flags) return E_POINTER;
        *flags = 0;
        ULARGE_INTEGER saved{};
        HRESULT hr = stream->Seek({}, STREAM_SEEK_CUR, &saved);
        if (FAILED(hr)) return hr;
        hr = read_image(stream, nullptr);
        LARGE_INTEGER position{};
        position.QuadPart = static_cast<LONGLONG>(saved.QuadPart);
        HRESULT restored = stream->Seek(position, STREAM_SEEK_SET, nullptr);
        if (FAILED(restored)) return restored;
        if (hr == WINCODEC_ERR_UNKNOWNIMAGEFORMAT || hr == WINCODEC_ERR_BADIMAGE) return S_OK;
        if (FAILED(hr)) return hr;
        *flags = WICBitmapDecoderCapabilityCanDecodeAllImages | WICBitmapDecoderCapabilityCanDecodeThumbnail;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE Initialize(IStream* stream, WICDecodeOptions) override {
        if (!stream) return E_POINTER;
        std::lock_guard lock(mutex_);
        if (frame_) return WINCODEC_ERR_WRONGSTATE;
        pixelart::Image image;
        HRESULT hr = read_image(stream, &image);
        if (FAILED(hr)) return hr;
        frame_.Attach(new (std::nothrow) Frame(std::move(image)));
        return frame_ ? S_OK : E_OUTOFMEMORY;
    }
    HRESULT STDMETHODCALLTYPE GetContainerFormat(GUID* format) override {
        if (!format) return E_POINTER;
        *format = GUID_ContainerFormatPixelArt;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetDecoderInfo(IWICBitmapDecoderInfo** result) override {
        if (!result) return E_POINTER;
        *result = nullptr;
        ComPtr<IWICImagingFactory> factory;
        HRESULT hr = imaging_factory(&factory);
        if (FAILED(hr)) return hr;
        ComPtr<IWICComponentInfo> component;
        hr = factory->CreateComponentInfo(CLSID_PixelArtDecoder, &component);
        return FAILED(hr) ? hr : component->QueryInterface(IID_PPV_ARGS(result));
    }
    HRESULT STDMETHODCALLTYPE CopyPalette(IWICPalette*) override { return WINCODEC_ERR_PALETTEUNAVAILABLE; }
    HRESULT STDMETHODCALLTYPE GetMetadataQueryReader(IWICMetadataQueryReader** out) override { return no_metadata(out); }
    HRESULT STDMETHODCALLTYPE GetColorContexts(UINT, IWICColorContext**, UINT* count) override { return no_profiles(count); }
    HRESULT STDMETHODCALLTYPE GetPreview(IWICBitmapSource** result) override {
        if (!result) return E_POINTER;
        *result = nullptr;
        std::lock_guard lock(mutex_);
        return frame_ ? frame_.CopyTo(result) : WINCODEC_ERR_NOTINITIALIZED;
    }
    HRESULT STDMETHODCALLTYPE GetThumbnail(IWICBitmapSource** result) override {
        if (!result) return E_POINTER;
        *result = nullptr;
        ComPtr<IWICBitmapFrameDecode> frame;
        HRESULT hr = GetFrame(0, &frame);
        return FAILED(hr) ? hr : frame->GetThumbnail(result);
    }
    HRESULT STDMETHODCALLTYPE GetFrameCount(UINT* count) override {
        if (!count) return E_POINTER;
        std::lock_guard lock(mutex_);
        *count = frame_ ? 1 : 0;
        return frame_ ? S_OK : WINCODEC_ERR_NOTINITIALIZED;
    }
    HRESULT STDMETHODCALLTYPE GetFrame(UINT index, IWICBitmapFrameDecode** result) override {
        if (!result) return E_POINTER;
        *result = nullptr;
        std::lock_guard lock(mutex_);
        if (!frame_) return WINCODEC_ERR_NOTINITIALIZED;
        return index == 0 ? frame_.CopyTo(result) : WINCODEC_ERR_FRAMEMISSING;
    }
private:
    std::mutex mutex_;
    ComPtr<IWICBitmapFrameDecode> frame_;
};

class Factory final : public ComObject<IClassFactory> {
public:
    HRESULT STDMETHODCALLTYPE CreateInstance(IUnknown* outer, REFIID iid, void** result) override {
        if (!result) return E_POINTER;
        *result = nullptr;
        if (outer) return CLASS_E_NOAGGREGATION;
        ComPtr<IWICBitmapDecoder> decoder;
        decoder.Attach(new (std::nothrow) Decoder);
        return decoder ? decoder->QueryInterface(iid, result) : E_OUTOFMEMORY;
    }
    HRESULT STDMETHODCALLTYPE LockServer(BOOL lock) override {
        if (lock) ++module_refs;
        else --module_refs;
        return S_OK;
    }
};
} // namespace

STDAPI DllGetClassObject(REFCLSID clsid, REFIID iid, void** result) {
    if (!result) return E_POINTER;
    *result = nullptr;
    if (clsid != CLSID_PixelArtDecoder) return CLASS_E_CLASSNOTAVAILABLE;
    ComPtr<IClassFactory> factory;
    factory.Attach(new (std::nothrow) Factory);
    return factory ? factory->QueryInterface(iid, result) : E_OUTOFMEMORY;
}

STDAPI DllCanUnloadNow() { return module_refs.load() == 0 ? S_OK : S_FALSE; }
