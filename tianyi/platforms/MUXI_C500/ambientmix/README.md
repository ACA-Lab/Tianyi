# AmbientMix on MetaX C500

[AmbientMix](https://huggingface.co/OedoSoldier/ambientmix) generates anime
illustrations. The first pass uses 20 DPM++ 2M Karras steps at 512 × 768,
guidance 7 and the penultimate CLIP layer (`clip_skip=1` in Diffusers).
The runner upscales with 4x-UltraSharp,
resizes to 1280 × 1920 with Lanczos and refines for 10 steps at strength 0.5.

## Inference

Export the 160 FP32 timestep frequencies once on an A100. All prompts and
seeds use the same frequencies.

```sh
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.ambientmix.capture
```

Copy `outputs/ambientmix-frequencies.pt` to `outputs/` in the C500 checkout.
Follow the [C500 setup](../README.md#setup) and run from the repository root.
The first run downloads the checkpoint, OrangeMix VAE, negative embeddings
and upscaler from the Hugging Face revisions in the
[A100 configuration](../../../models/ambientmix/config.json).

```sh
bash tianyi/platforms/MUXI_C500/ambientmix/run.sh \
  --prompt 'a small train station in the rain' --seed 42 --output /outputs/station.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores the final images
for the first 100 prompts with CPU seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ambientmix
```
