# Lumatales on MetaX C500

Lumatales is a FLUX.1-dev LoRA for scenes with cinematic lighting and soft shadows.
The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and [Lumatales](https://huggingface.co/Shakker-Labs/Lumatales-FL) from Hugging Face.

## Inference

Use the shared `tianyi:muxic500` image and set `MUXI_RENDER_DEVICE` to your card's render node.
The [A100 configuration](../../../models/shakker_lumatales/config.json) generates an
800 × 1920 image in 24 steps with guidance 3.5. Both platforms use BF16, model CPU
offload and the default LoRA scale of 1.0.

```sh
bash tianyi/platforms/MUXI_C500/shakker_lumatales/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/shakker_lumatales/bench.png
```

## Evaluation

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with seeds 42–141. Both platforms use the original prompts without a style prefix.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_lumatales
```
