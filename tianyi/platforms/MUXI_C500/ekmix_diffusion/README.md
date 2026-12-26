# Ekmix Diffusion on MetaX C500

[Ekmix Diffusion](https://huggingface.co/EK12317/Ekmix-Diffusion/tree/5ea7742a08855c4a86f89167505b96e36b69ae99)
is a Stable Diffusion text-to-image model. The [A100 entry point](../../../models/ekmix_diffusion/infer.py)
loads the Diffusers components from Hugging Face and the missing
[Stable Diffusion v1.5 tokenizer](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=dc983240dd78d8251f6bbad75fd837e54006b3cc)
from ModelScope. Both platforms use FP16, 50 DDIM steps, guidance 7.5, an
empty negative prompt and a seeded CPU generator for 512 × 512 images.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md), then run from
the repository root. The first run downloads the model and tokenizer.

```sh
bash tianyi/platforms/MUXI_C500/ekmix_diffusion/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/ekmix_diffusion/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates the first 100
prompts with seeds 42–141 and scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ekmix_diffusion
```
