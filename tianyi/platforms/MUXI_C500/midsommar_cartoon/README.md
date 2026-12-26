# Midsommar Cartoon on MetaX C500

Midsommar Cartoon is an SDXL LoRA for stylized illustrations. It uses the
[A100 settings](../../../models/midsommar_cartoon/config.json) with the adapter
at scale 1.0, FP16 weights, 20 Euler steps and guidance 5 at 768 × 768.

## Inference

[Build the shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads
[SDXL Base 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0)
from ModelScope and the [LoRA](https://huggingface.co/alvdansen/midsommarcartoon/tree/ee25b0353dae9bf19f5e3e733e651e7870020386)
from Hugging Face. The launcher enables MACA's A100-compatible random generator.

```sh
bash tianyi/platforms/MUXI_C500/midsommar_cartoon/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/midsommar_cartoon/bench.png
```

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
unchanged with seeds 42–141. The CPU scorer averages single-object and
two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model midsommar_cartoon
```
