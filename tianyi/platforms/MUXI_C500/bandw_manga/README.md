# BandW Manga on MetaX C500

BandW Manga is an SDXL LoRA for monochrome illustrations with bold outlines.
The [A100 settings](../../../models/bandw_manga/config.json) use the adapter
at scale 1.0 in FP16, with 20 Euler steps and guidance 5 at 768 × 768.

## Inference

[Build the shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads
[SDXL Base 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0)
from ModelScope and the [LoRA](https://huggingface.co/alvdansen/BandW-Manga/tree/df3165d7a502f90668540ab1188a36e013cd5d0f)
from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/bandw_manga/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bandw_manga/bench.png
```

## Evaluation

Generate one image for each of the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with seeds 42–141. The CPU evaluator averages single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bandw_manga
```
