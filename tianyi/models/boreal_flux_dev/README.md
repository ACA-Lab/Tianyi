# Boreal FLUX Dev v0.4

This [Boreal LoRA](https://huggingface.co/kudzueye/Boreal) runs on FLUX.1-dev in BF16 with model CPU offload. The launcher downloads the pinned base and adapter.

```bash
bash tianyi/models/boreal_flux_dev/run.sh --prompt "a photo of a bench" --output /outputs/boreal.png
python3 -m evaluation.geneval.evaluate --model boreal_flux_dev
```

The [GenEval](../../../evaluation/geneval/) run generated one image for each of the first 100 prompts. The detector marked 80/80 single-object images and 15/20 two-object images correct, for a mean category accuracy of **0.875**.
