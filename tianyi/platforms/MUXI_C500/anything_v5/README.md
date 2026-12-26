# Anything v5

Anything v5 is a Stable Diffusion 1.5 model for anime-style text-to-image generation. The shared loader downloads the Diffusers checkpoint from Hugging Face. [Published checkpoint](https://huggingface.co/stablediffusionapi/anything-v5/tree/095f2abb647d239d7988e34ea236d20153f11573)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/anything_v5/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/anything-v5.png
```

The separate GenEval evaluator uses the same 100 prompts, FP16 text encoding and denoising, FP32 VAE decoding, 50 PNDM steps, guidance 7.5, 512 × 512 resolution and CPU seeds 42–141 on both platforms. The archived C500 images and the A100 rerun both scored 0.75 with the same scorer. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anything_v5
```
