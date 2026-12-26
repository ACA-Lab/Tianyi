# Japanese Stable Diffusion XL on MetaX C500

Japanese SDXL uses a Japanese text encoder to generate images from prompts.
Accept the [Hugging Face model terms](https://huggingface.co/stabilityai/japanese-stable-diffusion-xl)
and set `HF_TOKEN` for the first download. The [A100 loader](../../../models/japanese_stable_diffusion_xl/infer.py)
loads the author's pipeline, FP16 weights and FP32 VAE decoder.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to your allocated render node. The sampler uses
50 PNDM steps, guidance 7.5, an empty negative prompt and a CPU generator.

```sh
bash tianyi/platforms/MUXI_C500/japanese_stable_diffusion_xl/run.sh \
  --prompt "ベンチの写真" --seed 42 --output /outputs/bench.png
```

C500 accumulates 16 UNet convolutions in FP32 and returns FP16 values.
The 46 GroupNorm layers round the mean and inverse standard deviation to
FP16 before the FP32 affine transform.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
at 512 × 512 with seeds 42–141. The CPU detector accepted 41/80 single-object
and 1/20 two-object images. Mean category accuracy was **0.28125** on C500
and **0.275** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model japanese_stable_diffusion_xl
```
