# Kukicha on MetaX C500

[Kukicha](https://huggingface.co/Aotsuyu/Kukicha) is a Stable Diffusion 1.5
checkpoint for anime illustrations. The first run downloads the HoloKukiv2.2
weights, [SD 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)
and [CLIP files](https://huggingface.co/unsloth/FLUX.1-schnell).

## Inference

Follow the [C500 setup](../README.md#setup) and run from the repository root.
The launcher enables the A100 random stream. Both platforms use the same
[sampling settings](../../../models/kukicha/config.json) for FP16
inference at 512 × 512 with 20 DDIM steps with eta 0 and guidance 7.5.

```bash
tianyi/platforms/MUXI_C500/kukicha/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/kukicha/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image for
each of the first 100 prompts with seeds 42–141 and scores them on the CPU.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model kukicha
```
