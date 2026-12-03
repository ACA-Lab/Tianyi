#!/usr/bin/env bash
set -eu

# x264 core 163 and FFmpeg 4.4.2 match the archived video encoder and X-Dance preprocessor.
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    build-essential ca-certificates curl libx264-dev=2:0.163.3060+git5db6aa6-2build1 libzimg-dev=3.0.3+ds1-1 nasm pkg-config xz-utils zlib1g-dev
curl -fsSL https://ffmpeg.org/releases/ffmpeg-4.4.2.tar.xz -o /tmp/ffmpeg.tar.xz
mkdir -p /tmp/ffmpeg /opt/ffmpeg44/bin /opt/ffmpeg44/licenses
tar -xf /tmp/ffmpeg.tar.xz --strip-components=1 -C /tmp/ffmpeg
cd /tmp/ffmpeg
# Link the codec and C runtime statically so both the Ubuntu and Debian image can use this binary.
rm /usr/lib/x86_64-linux-gnu/libx264.so /usr/lib/x86_64-linux-gnu/libzimg.so
./configure --disable-autodetect --disable-doc --disable-debug --disable-ffplay --disable-ffprobe \
    --disable-network --disable-everything --enable-ffmpeg --enable-gpl --enable-zlib --enable-libx264 --enable-libzimg \
    --pkg-config-flags=--static --enable-protocol=file,pipe --enable-demuxer=mov,rawvideo,image2,matroska,wav \
    --enable-decoder=h264,hevc,rawvideo,mjpeg,png,ffv1,aac,pcm_s16le \
    --enable-parser=h264,hevc,mjpeg,png,aac --enable-encoder=libx264,png,rawvideo,ffv1,aac,wrapped_avframe \
    --enable-muxer=mp4,image2,hash,rawvideo,matroska,null --enable-filter=fps,scale,pad,format,crop,setsar,colorbalance,eq,gblur,aresample,aformat,anull,select,setpts,ssim,zscale \
    --extra-ldflags=-static --extra-libs="-lpthread -lm -ldl"
make -j4 ffmpeg
cp ffmpeg /opt/ffmpeg44/bin/
cp COPYING.GPLv2 /opt/ffmpeg44/licenses/FFmpeg-GPLv2.txt
cp /usr/share/doc/libx264-dev/copyright /opt/ffmpeg44/licenses/x264-copyright
cp /usr/share/doc/libzimg-dev/copyright /opt/ffmpeg44/licenses/zimg-copyright
