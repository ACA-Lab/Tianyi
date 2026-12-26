# Graphic Novel Illustration on MetaX C500

[Graphic Novel Illustration](https://huggingface.co/blink7630/graphic-novel-illustration)
is a LoRA for drawing comic panels with SDXL Base 1.0. The C500 launcher uses
the [SDXL loader](../../../models/diffusion_lora.py) with
the default adapter scale of 1.0. It generates a 512 × 512 image in FP16 with
20 Euler steps and guidance 5. It adds the trigger `graphic novel illustration`
to each prompt, draws noise on CPU and disables watermarking.

## Inference

Follow the [C500 setup](../README.md#setup) to build the shared image and
select a render node. The first run downloads the [SDXL base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0)
from ModelScope and the adapter from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/graphic_novel_illustration/run.sh \
  --prompt 'a detective under a streetlight in the rain' --seed 42 --output /outputs/graphic_novel_illustration.png
```

## Evaluation

Run [GenEval](../../../../evaluation/geneval/README.md) from the repository root.
The CPU evaluator scores one image per prompt and averages the accuracies
for 80 single-object and 20 two-object prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model graphic_novel_illustration
```
