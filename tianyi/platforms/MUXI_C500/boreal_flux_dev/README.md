# Boreal FLUX Dev v0.4 on MetaX C500

[Boreal FLUX Dev v0.4](https://huggingface.co/kudzueye/Boreal) is a text-to-image LoRA for FLUX.1-dev. The pipeline loads the v0.4 adapter at scale 1.0 and runs in BF16 with model CPU offload.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the adapter from Hugging Face.

The [A100 sampling settings](../../../models/boreal_flux_dev/config.json) use 20 steps, guidance 3.5 and a maximum sequence length of 256 to generate one 512 × 512 image per prompt.

```sh
bash tianyi/platforms/MUXI_C500/boreal_flux_dev/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses device seeds 42–141 for the original 100 prompts. The CPU detector scores the single-object and two-object groups separately.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model boreal_flux_dev
```
