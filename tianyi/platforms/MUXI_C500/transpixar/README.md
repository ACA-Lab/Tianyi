# TransPixar on MetaX C500

[TransPixar](https://huggingface.co/wileewang/TransPixar) adds transparency to
CogVideoX-5B. It generates a premultiplied RGB video and a matching alpha
matte from the same prompt.

## Inference

Follow the [C500 setup](../README.md#setup). Prepare the shared
[rounding tables](../photomaker_v2/README.md#inference) once and put
`photomaker.npz` in `outputs/`. The runner downloads the
[CogVideoX checkpoint and RGBA LoRA](../../../models/transpixar/config.json)
from Hugging Face and keeps the BF16 models on one C500.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/transpixar/run.sh \
  --prompt "a bird and a cat" --seed 42 --output /outputs/bird.mp4
```

The 50-step DPM sampler uses dynamic guidance with scale 6. Both
`outputs/bird.mp4` and `outputs/native_alpha/bird.mp4` contain 49 frames
at 720 × 480 and 8 fps.

## Evaluation

Keep `TIANYI_ASSET_DIR` set. [VBench](../../../../evaluation/vbench_t2v/MUXI_C500.md#transpixar-on-c500)
scores the RGB clips from 15 prompts (seeds 42–56) on CPU and averages the 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model transpixar
```
