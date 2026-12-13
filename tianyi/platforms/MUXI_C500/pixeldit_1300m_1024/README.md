# PixelDiT-1300M on MetaX C500

PixelDiT generates 1024 × 1024 images directly in RGB space. The C500
runner uses the [A100 entry point](../../../models/pixeldit_1300m_1024/infer.py)
with the same BF16 model and Gemma 2 encoder. It samples 50 steps with
flow DPM-Solver, guidance 2.75, shift 4 and the negative prompt
`low quality, blurry, distorted`.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) and run from
the repository root. The first run downloads [PixelDiT](https://huggingface.co/nvidia/PixelDiT-1300M-1024px/tree/7c63b99a7a399918a1d6478b095698a65f664847)
and [Gemma 2](https://huggingface.co/Efficient-Large-Model/gemma-2-2b-it/tree/569d9809d0c8b6722d4d31b5a77a2ec7a400650a)
from Hugging Face. The [NVIDIA source license](https://github.com/NVlabs/PixelDiT/blob/41f73006ae532b0b41fee72b181dc22891a5a01a/LICENSE)
limits use to research and evaluation.

```sh
bash tianyi/platforms/MUXI_C500/pixeldit_1300m_1024/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/pixeldit_1300m_1024/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts with device seeds 42–141. Each image goes through the original
JPEG writer before conversion to RGB PNG for the CPU detector.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixeldit_1300m_1024
```
