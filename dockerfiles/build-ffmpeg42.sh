#!/usr/bin/env bash
set -eu

# Build the encoder used for LTX-Video 0.9.7 Canny and ChronoEdit clips.
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
x264=0a84d986e7020f8344f00752e3600b9769cc1e85
prefix=/opt/ffmpeg42
cd "$work"
mkdir x264 ffmpeg
curl -fsSL --retry 3 "https://codeload.github.com/mirror/x264/tar.gz/$x264" \
    | tar -xz --strip-components=1 -C x264
curl -fsSL --retry 3 https://ffmpeg.org/releases/ffmpeg-4.2.7.tar.xz \
    | tar -xJ --strip-components=1 -C ffmpeg

cd x264
./configure --prefix="$work/codec" --enable-static --disable-cli
make -j4 install-lib-static

cd ../ffmpeg
PKG_CONFIG_PATH="$work/codec/lib/pkgconfig" ./configure \
    --disable-debug --disable-doc --disable-network --disable-autodetect \
    --disable-ffplay --disable-ffprobe --disable-everything \
    --enable-ffmpeg --enable-gpl --enable-zlib --enable-libx264 --pkg-config-flags=--static \
    --enable-protocol=file,pipe --enable-demuxer=image2,image2pipe,mov,wav,rawvideo \
    --enable-decoder=mjpeg,png,pcm_s16le,rawvideo --enable-parser=mjpeg,png,h264,aac \
    --enable-encoder=libx264,wrapped_avframe,aac --enable-muxer=mp4,null \
    --enable-filter=fps,format,scale,aresample,anull --extra-ldflags=-static
make -j4 ffmpeg
install -Dm755 ffmpeg "$prefix/bin/ffmpeg"
install -Dm644 COPYING.GPLv2 "$prefix/licenses/FFmpeg-GPLv2.txt"
install -Dm644 ../x264/COPYING "$prefix/licenses/x264-COPYING"
