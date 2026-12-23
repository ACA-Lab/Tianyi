# AnyPastel on A100

AnyPastel generates anime illustrations in pastel colors. The launcher loads the AnyPastel-nsfw-fp16 checkpoint.

## Inference

The first run downloads the [weights](https://huggingface.co/m4gnett/any-pastel/blob/2b99740da406d414a0e778d6f1c2b88b71b684f6/AnyPastel-nsfw-fp16.safetensors) from Hugging Face and the [pipeline configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=dc983240dd78d8251f6bbad75fd837e54006b3cc) from ModelScope.
The text encoder, UNet and VAE run in FP16.

```sh
bash tianyi/models/any_pastel/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141 on the CPU. The [preset](config.json) generates 512 × 512
images with 50 DDIM steps and guidance 7.5.

```sh
python3 evaluation/geneval/evaluate.py --model any_pastel
```
