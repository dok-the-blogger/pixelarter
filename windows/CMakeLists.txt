cmake_minimum_required(VERSION 3.24)
project(PixelArtCodec VERSION 0.1.0 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

include(FetchContent)
FetchContent_Declare(yyjson
    URL https://codeload.github.com/ibireme/yyjson/tar.gz/8b4a38dc994a110abaec8a400615567bd996105f
    URL_HASH SHA256=94e9c90f8f12d8329f2c0756782d21e5c278729023cd2c5fe47e323a35947ed6
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(yyjson)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(registry "${CMAKE_CURRENT_SOURCE_DIR}/../src/pixelarter/palette/registry.py")
set(header "${CMAKE_CURRENT_BINARY_DIR}/builtin_palettes.h")
add_custom_command(OUTPUT "${header}"
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/codec/generate_palettes.py" "${registry}" "${header}"
    DEPENDS codec/generate_palettes.py "${registry}" VERBATIM)

add_library(pixelart_image STATIC codec/image.cpp "${header}")
target_include_directories(pixelart_image PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(pixelart_image PRIVATE yyjson)
if(WIN32)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE)
    add_library(PixelArtCodec SHARED codec/codec.cpp codec/codec.def)
    set_target_properties(PixelArtCodec PROPERTIES PREFIX "")
    target_link_libraries(PixelArtCodec PRIVATE pixelart_image ole32 windowscodecs uuid)
    add_executable(wic_check tests/wic_check.cpp)
    target_include_directories(wic_check PRIVATE codec)
    target_link_libraries(wic_check PRIVATE ole32 windowscodecs shell32 gdi32 user32 uuid)
    if(MINGW)
        target_link_options(PixelArtCodec PRIVATE -static)
        target_link_options(wic_check PRIVATE -static -municode)
    endif()
    install(TARGETS PixelArtCodec RUNTIME DESTINATION .)
    install(FILES "${yyjson_SOURCE_DIR}/LICENSE" DESTINATION . RENAME yyjson-LICENSE.txt)
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../LICENSE" DESTINATION . RENAME pixelarter-LICENSE.txt)
endif()
