# Blue Pencil v9b on MetaX C500

Blue Pencil v9b is a Stable Diffusion 1.5 model for anime illustrations.
The first run downloads the [v9b checkpoint](https://huggingface.co/bluepen5805/blue_pencil),
the [SD 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)
and the [CLIP text encoder and tokenizer](https://huggingface.co/unsloth/FLUX.1-schnell).

## Inference

Follow the [C500 setup](../README.md#setup) and run from the repository root.
The C500 launcher uses the A100 random stream and the same
[sampling settings](../../../models/blue_pencil_v9b/config.json).
It runs in FP16 at 512 × 512 with 20 DDIM steps with eta 0 and guidance 7.5.

```bash
tianyi/platforms/MUXI_C500/blue_pencil_v9b/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores one image per
prompt for the first 100 prompts, using seeds 42–141.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model blue_pencil_v9b
```
