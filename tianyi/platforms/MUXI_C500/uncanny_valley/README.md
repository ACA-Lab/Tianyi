# Uncanny Valley on MetaX C500

Uncanny Valley is a Stable Diffusion 1.5 checkpoint for text-to-image generation.
C500 uses the [A100 pipeline](../../../models/uncanny_valley/infer.py) with an
FP16 denoiser and text encoder. The VAE decodes in FP32. Each 512 × 512 image
uses 50 DDIM steps, guidance 7.5 and a CPU random generator.

## Inference

Set `MUXI_RENDER_DEVICE` to your allocated render node. On first use, the shared
C500 image downloads [Uncanny Valley](https://huggingface.co/deadman44/Miscellaneous_test_models/blob/65ee447716859833f7d8c6d67298b7a03700953f/Uncanny%20Valley.safetensors),
the [SD 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/blob/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/v1-inference.yaml)
and [CLIP files](https://huggingface.co/unsloth/FLUX.1-schnell/tree/9df3faa7ae3b6ddf0b2b69bb78616372897cc65c).

```sh
bash tianyi/platforms/MUXI_C500/uncanny_valley/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/uncanny_valley/bench.png
```

## Evaluation

Run [GenEval](../../../../evaluation/geneval/README.md) on the same 100 prompts
and seeds 42–141 as A100. The score averages single-object and two-object accuracy.
C500 scored 0.7125 and A100 scored 0.71875. Both got 9/20 two-object prompts
correct. On single objects, C500 got 78/80 and A100 got 79/80.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model uncanny_valley
```
