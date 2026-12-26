# Kontext Chinese Ink on MetaX C500

The [Chinese Ink LoRA](https://huggingface.co/Owen777/Kontext-Style-Loras)
adapts FLUX.1 Kontext to edit images in an ink painting style. The
[A100 loader](../../../models/kontext_chinese_ink/infer.py) downloads the
[base model](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev)
from ModelScope and the Chinese Ink weights from Hugging Face.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example input · [castle.jpg](../../../models/kontext_chinese_ink/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/kontext_chinese_ink/run.sh \
  --image /workspace/tianyi/models/kontext_chinese_ink/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/ink.png
```

The runner fits the source to 1024 × 1024 with Lanczos. It uses BF16,
model CPU offload, adapter weight 1, 24 steps and guidance 3.5.
C500 enables A100-compatible random numbers during generation.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) scores the edited images
against 50 original photos and instructions with seeds 42–91. The normalized
mean was **0.738** on C500 and **0.724** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model kontext_chinese_ink
```
