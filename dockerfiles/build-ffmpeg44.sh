#!/usr/bin/env bash
set -eu

# x264 core 163 and FFmpeg 4.4.2 match the archived video encoder and X-Dance preprocessor.
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    build-essential ca-certificates curl libx264-dev=2:0.163.3060+git5db6aa6-2build1 libzimg-dev=3.0.3+ds1-1 meson nasm ninja-build pkg-config xz-utils zlib1g-dev
curl -fsSL https://downloads.videolan.org/pub/videolan/dav1d/0.9.2/dav1d-0.9.2.tar.xz -o /tmp/dav1d.tar.xz
mkdir -p /tmp/dav1d
tar -xf /tmp/dav1d.tar.xz --strip-components=1 -C /tmp/dav1d
meson setup /tmp/dav1d/build /tmp/dav1d --prefix=/usr/local --libdir=lib \
    --default-library=static --buildtype=release -Denable_tools=false -Denable_tests=false
ninja -C /tmp/dav1d/build -j4 install
export PKG_CONFIG_PATH=/usr/local/lib/pkgconfig
curl -fsSL https://ffmpeg.org/releases/ffmpeg-4.4.2.tar.xz -o /tmp/ffmpeg.tar.xz
mkdir -p /tmp/ffmpeg /opt/ffmpeg44/bin /opt/ffmpeg44/licenses
tar -xf /tmp/ffmpeg.tar.xz --strip-components=1 -C /tmp/ffmpeg
cd /tmp/ffmpeg
# Link the codec and C runtime statically so both the Ubuntu and Debian image can use this binary.
rm /usr/lib/x86_64-linux-gnu/libx264.so /usr/lib/x86_64-linux-gnu/libzimg.so
./configure --disable-autodetect --disable-doc --disable-debug --disable-ffplay --disable-ffprobe \
    --disable-network --disable-everything --enable-ffmpeg --enable-gpl --enable-zlib --enable-libdav1d --enable-libx264 --enable-libzimg \
    --pkg-config-flags=--static --enable-protocol=file,pipe --enable-demuxer=mov,rawvideo,image2,matroska,wav,flv \
    --enable-indev=lavfi --enable-filter=testsrc2,color \
    --enable-decoder=wrapped_avframe,libdav1d,h264,hevc,mpeg4,vp8,vp9,rawvideo,mjpeg,png,ffv1,aac,pcm_s16le,vp6f \
    --enable-parser=av1,h264,hevc,mpeg4video,vp8,vp9,mjpeg,png,aac --enable-encoder=libx264,png,rawvideo,ffv1,aac,pcm_s16le,wrapped_avframe \
    --enable-muxer=mp4,image2,hash,rawvideo,matroska,null,wav --enable-filter=fps,scale,pad,format,crop,setsar,colorbalance,eq,gblur,aresample,aformat,anull,select,split,setpts,asetpts,trim,atrim,ssim,psnr,zscale,minterpolate,tpad,zoompan \
    --extra-ldflags=-static --extra-libs="-lpthread -lm -ldl"
make -j4 ffmpeg
cp ffmpeg /opt/ffmpeg44/bin/
cp COPYING.GPLv2 /opt/ffmpeg44/licenses/FFmpeg-GPLv2.txt
cp /tmp/dav1d/COPYING /opt/ffmpeg44/licenses/dav1d-COPYING
cp /usr/share/doc/libx264-dev/copyright /opt/ffmpeg44/licenses/x264-copyright
cp /usr/share/doc/libzimg-dev/copyright /opt/ffmpeg44/licenses/zimg-copyright
