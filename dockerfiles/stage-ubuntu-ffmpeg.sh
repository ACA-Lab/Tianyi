#!/bin/sh
set -eu

version=$1
x264=$2
root=$3

apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    "ffmpeg=$version" "$x264"
mkdir -p "$root/bin" "$root/lib" "$root/share/doc"
for tool in ffmpeg ffprobe; do
    cp "/usr/bin/$tool" "$root/$tool"
    dependencies=$(ldd "/usr/bin/$tool")
    printf '%s\n' "$dependencies" | awk '$2 == "=>" && $3 ~ /^\// { print $3 }' |
        while IFS= read -r library; do cp -L "$library" "$root/lib/"; done
    cat > "$root/bin/$tool" <<'EOF'
#!/bin/sh
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
exec "$root/ld-linux-x86-64.so.2" --inhibit-cache --library-path "$root/lib" "$root/${0##*/}" "$@"
EOF
    chmod 755 "$root/bin/$tool"
done
cp -L /lib64/ld-linux-x86-64.so.2 "$root/"
cp -L /usr/share/doc/ffmpeg/copyright "$root/share/doc/ffmpeg-copyright"
cp -L "/usr/share/doc/${x264%%=*}/copyright" "$root/share/doc/x264-copyright"
