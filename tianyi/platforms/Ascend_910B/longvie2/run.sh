#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/workspace:/opt/tianyi/longvie2:/opt/tianyi/longvie2/utils:/opt/sd1:/opt/sd15:/opt/wan:/opt/flux

case ${1:-} in
    --prepare)
        shift
        exec bash "$root/scripts/run_ascend910b.sh" --bash -c \
            'PATH="/opt/ffmpeg44/bin:$PATH" TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=4 exec python -m evaluation.movi_longvie2.prepare "$@"' \
            bash --device cpu --output /outputs "$@"
        ;;
    --evaluate)
        shift
        exec bash "$root/scripts/run_ascend910b.sh" --bash -c \
            'PATH="/opt/ffmpeg44/bin:$PATH" TORCH_DEVICE_BACKEND_AUTOLOAD=0 exec python -m evaluation.movi_longvie2.score "$@"' bash "$@"
        ;;
esac

exec bash "$root/scripts/run_ascend910b.sh" --bash -c \
    'OMP_NUM_THREADS=4 TORCH_COMPILE_DISABLE=1 exec python -m tianyi.platforms.Ascend_910B.longvie2.infer "$@"' bash "$@"
