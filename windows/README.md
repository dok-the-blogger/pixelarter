# Open .pixelart images on Windows

1. Open a successful [Windows imaging codec build](https://github.com/dok-the-blogger/pixelarter/actions/workflows/windows-codec.yml). Download the **Pixelarter-Windows-x64** artifact and extract its ZIP.
2. Double-click **Pixelarter-Windows-x64.msi** and approve the installation. It installs the 64-bit decoder in Program Files and registers it for all users. Python and the training environment are unnecessary.
3. In File Explorer, use medium or larger icons on the project's `examples` directory. The red and white pixels of `small_embedded.pixelart` should appear in its thumbnail. Enable thumbnail display in Explorer if the folder shows icons for all image types.

64-bit WIC applications receive one BGRA frame at the original logical dimensions.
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

The codec reads UTF-8 v1 `rows` files with embedded hex colors, both project
palettes and an optional transparent index. JSON whitespace and property order
are unrestricted. The native palettes are generated from the Python registry at
build time. Thumbnails use nearest-neighbor scaling. 32-bit and ARM64-native
applications need a matching codec build. The x64 decoder accepts files up to
16 MiB and up to 4,194,304 logical pixels.

## Build the MSI

On Windows x64 install Visual Studio 2022 with Desktop development with C++,
CMake 3.24+, Python 3.11+ and WiX Toolset 3.14. Run from the checkout:

```powershell
.\windows\build.ps1
```

The build downloads the pinned yyjson source archive and verifies its SHA-256.
The installer is written to `build\windows\Pixelarter-Windows-x64.msi`.
To exercise the install and uninstall cycle on a clean Windows test machine
with administrator rights:

```powershell
.\windows\tests\installed.ps1
```
