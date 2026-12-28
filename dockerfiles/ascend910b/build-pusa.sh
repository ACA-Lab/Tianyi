#!/usr/bin/env bash
set -euo pipefail

revision=8a8c4f523a0cadb94ab7c9f1e0620a4847b92991
source="Pusa-VidGen-$revision"
root=/opt/tianyi/pusa
mkdir -p "$root"
curl -fsSL --retry 3 "https://codeload.github.com/Yaofang-Liu/Pusa-VidGen/tar.gz/$revision" -o pusa.tgz
echo '7466abe1b9296542b96a4f0181d58665444c34439fe5167923983b192833df5b  pusa.tgz' | sha256sum -c -
tar xzf pusa.tgz --strip-components=1 -C "$root" "$source/LICENSE"
tar xzf pusa.tgz --strip-components=2 --exclude=__pycache__ -C "$root" "$source/PusaV1/diffsynth"
patch -l -p1 --fuzz=0 -d "$root" < pusa.patch
ln -s /opt/pixart/ftfy /opt/pixart/wcwidth "$root/"

# Keep the Wan registry and PEFT loader without importing other DiffSynth pipelines.
cd "$root/diffsynth"
cat > __init__.py <<'PY'
from .models import ModelManager
from .pipelines.wan_video_pusa_multi_frames import PusaMultiFramesPipeline
from .data.video import save_video
PY
echo 'from .model_manager import ModelManager' > models/__init__.py
echo 'from .wan_prompter import WanPrompter' > prompters/__init__.py
for package in data schedulers configs pipelines; do
    : > "$package/__init__.py"
done
sed -i '/^from \.downloader/,/^from \.\.configs\.model_config/ { /^from \.lora\|^from \.\.configs/!d; }' models/model_manager.py
sed -i -n '/^import torch$/p; /^from \.wan_video_/p; /^class GeneralLoRAFromPeft:/,/^class HunyuanVideoLoRAFromCivitai/ { /^class HunyuanVideoLoRAFromCivitai/!p; }' models/lora.py
printf '\ndef get_lora_loaders():\n    return [GeneralLoRAFromPeft()]\n' >> models/lora.py
{
    grep '^from \.\.models\.wan_video_' configs/model_config.py
    echo 'model_loader_configs = ['
    grep '^    (None, .*"wan_video_' configs/model_config.py
    echo ']'
    echo 'huggingface_model_loader_configs = []'
    echo 'patch_model_loader_configs = []'
} > configs/wan.py
mv configs/wan.py configs/model_config.py
sed -i 's/torch.cuda.empty_cache()/torch.npu.empty_cache()/' pipelines/base.py
