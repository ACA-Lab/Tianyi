# DMD2 on MetaX C500

DMD2 is a LoRA that reduces Stable Diffusion XL generation to four steps.
C500 uses the [A100 settings](../../../models/dmd2/config.json) to generate
1024 × 1024 images in FP16 with guidance 0. The LCM scheduler runs at
timesteps 999, 749, 499 and 249.

## Inference

Set `MUXI_RENDER_DEVICE` to the allocated card’s render node and run from
the repository root with the shared `tianyi:muxic500` image. The first run
downloads the [SDXL base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0/files?Revision=3bc892782d6062ef9e880390ee8b2d5d69273f38)
from ModelScope and the [four-step LoRA](https://huggingface.co/tianweiy/DMD2/tree/be22767697a1f3ca656b73c776e15fa335c86c6c)
from Hugging Face. The pipeline fuses the LoRA at scale 1.

```sh
bash tianyi/platforms/MUXI_C500/dmd2/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/dmd2/bench.png
```

## Evaluation

Generate and score one image for each of the first 100
[GenEval prompts](../../../../evaluation/geneval/README.md).
Both platforms use CPU seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dmd2
```
