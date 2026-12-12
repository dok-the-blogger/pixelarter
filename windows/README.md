# Open .pixelart images on Windows

1. Open a successful [Windows imaging codec build](https://github.com/dok-the-blogger/pixelarter/actions/workflows/windows-codec.yml). Download the **Pixelarter-Windows-x64** artifact and extract its ZIP.
2. Double-click **Pixelarter-Windows-x64.msi** and approve the installation. It installs the 64-bit decoder in Program Files and registers it for all users. Python and the training environment are unnecessary.
3. In File Explorer, use medium or larger icons on the project's `examples` directory. The red and white pixels of `small_embedded.pixelart` should appear in its thumbnail. Enable thumbnail display in Explorer if the folder shows icons for all image types.

Version **0.2.0** upgrades earlier versions and reads binary v2 and JSON v1.
64-bit WIC applications receive one BGRA frame at the intended integer pixel size.
For example, a logical 16×16 icon with 3 px cells opens at 48×48. V1 defaults
to 2 px. The frame copies requested regions directly from the logical grid.
Applications control their own subsequent fit-to-window scaling and zoom.
Where classic Windows Photo Viewer is installed, setup registers it as an open
option and supplies an initial association for an unassociated extension.
An existing preferred viewer can be changed using **Open with**. Modern Microsoft
Photos and other viewers may filter extensions or use their own decoding engines.
If version 0.1.0 shows thumbnails but double-clicking a file opens no window,
install version 0.1.1 or later over it. The updated association passes the
filename to classic Photo Viewer in the form its entry point expects.

To uninstall, open **Settings → Apps → Installed apps** and remove
**Pixelarter Windows Imaging Codec (x64)**. Open a new viewer process after a
codec change. Previously cached Explorer thumbnails may persist.

## Format support

The codec uses the [same palette codes and RGB order](../docs/pixelart_format.md)
as the Python writer, generated from its registry at build time. Thumbnails
use integer enlargement and nearest-neighbor reduction for oversized images.
32-bit and ARM64-native applications need a matching codec build.

V1 accepts JSON whitespace and property order variations, up to 16 MiB and
4,194,304 cells. V2 supports raw and zlib streams, rows and clipped 8×8 tiles,
up to 36 MiB and 16,777,216 cells. An intended display exceeding 67,108,864
pixels falls back to the logical size. Neither viewer nor decoder rewrites files.

## Portable decoder tests

These checks build the decoding library and test full and partial scanlines
on Linux, macOS or Windows. WIC installation and the Shell require Windows.

```sh
cmake -S windows -B build/codec -DBUILD_TESTING=ON
cmake --build build/codec --config Release
ctest --test-dir build/codec -C Release --output-on-failure
```

## Build the MSI

On Windows x64 install Visual Studio 2022 with Desktop development with C++,
CMake 3.24+, Python 3.11+ and WiX Toolset 3.14. Run from the checkout:

```powershell
.\windows\build.ps1
```

The build downloads the pinned yyjson and zlib source archives and verifies both SHA-256 digests.
The installer is written to `build\windows\Pixelarter-Windows-x64.msi`.
To exercise the install and uninstall cycle on a clean Windows test machine
with administrator rights:

```powershell
.\windows\tests\installed.ps1
```
