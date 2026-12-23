# DateMix on A100

DateMix is a Stable Diffusion 1.5 checkpoint for illustrations.

## Inference

The first run downloads the [weights](https://huggingface.co/Hemlok/DateMix/blob/99635b6d35ce4c7f502bd6964cbdc0b142cac33a/DateMix.safetensors) from Hugging Face and the [pipeline configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=dc983240dd78d8251f6bbad75fd837e54006b3cc) from ModelScope.
The text encoder, UNet and VAE run in FP16.

```sh
bash tianyi/models/datemix/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141 on the CPU. The [preset](config.json) generates 512 × 512
images with 50 DDIM steps, guidance 7 and the penultimate CLIP layer.

```sh
python3 evaluation/geneval/evaluate.py --model datemix
```
