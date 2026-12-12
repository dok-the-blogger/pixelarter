cmake_minimum_required(VERSION 3.24)
project(PixelArtCodec VERSION 0.2.0 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

include(FetchContent)
FetchContent_Declare(yyjson
    URL https://codeload.github.com/ibireme/yyjson/tar.gz/8b4a38dc994a110abaec8a400615567bd996105f
    URL_HASH SHA256=94e9c90f8f12d8329f2c0756782d21e5c278729023cd2c5fe47e323a35947ed6
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
set(ZLIB_BUILD_SHARED OFF CACHE BOOL "" FORCE)
set(ZLIB_BUILD_STATIC ON CACHE BOOL "" FORCE)
set(ZLIB_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(ZLIB_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(zlib
    URL https://codeload.github.com/madler/zlib/tar.gz/refs/tags/v1.3.2
    URL_HASH SHA256=b99a0b86c0ba9360ec7e78c4f1e43b1cbdf1e6936c8fa0f6835c0cd694a495a1
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(yyjson zlib)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(registry "${CMAKE_CURRENT_SOURCE_DIR}/../src/pixelarter/palette/registry.py")
set(header "${CMAKE_CURRENT_BINARY_DIR}/builtin_palettes.h")
add_custom_command(OUTPUT "${header}"
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/codec/generate_palettes.py" "${registry}" "${header}"
    DEPENDS codec/generate_palettes.py "${registry}" VERBATIM)

add_library(pixelart_image STATIC codec/image.cpp codec/binary.cpp "${header}")
target_include_directories(pixelart_image PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(pixelart_image PRIVATE yyjson zlibstatic)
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
    install(FILES "${zlib_SOURCE_DIR}/LICENSE" DESTINATION . RENAME zlib-LICENSE.txt)
    install(FILES "${yyjson_SOURCE_DIR}/LICENSE" DESTINATION . RENAME yyjson-LICENSE.txt)
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../LICENSE" DESTINATION . RENAME pixelarter-LICENSE.txt)
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(decoder_check tests/decoder_check.cpp)
    target_include_directories(decoder_check PRIVATE codec)
    target_link_libraries(decoder_check PRIVATE pixelart_image)
    set(fixtures "${CMAKE_CURRENT_BINARY_DIR}/fixtures")
    add_test(NAME pixelart_fixtures COMMAND Python3::Interpreter
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures.py" "${fixtures}")
    add_test(NAME pixelart_decode COMMAND decoder_check "${fixtures}")
    set_tests_properties(pixelart_decode PROPERTIES DEPENDS pixelart_fixtures)
endif()
