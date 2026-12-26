# FLUX Synthetic Anime on MetaX C500

[FLUX Synthetic Anime](https://huggingface.co/dataautogpt3/FLUX-SyntheticAnime) adapts FLUX.1-dev to generate anime illustrations from text. The pipeline applies the named LoRA at scale 1.0 with BF16 weights and model CPU offload.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the adapter from Hugging Face.

The [A100 configuration](../../../models/flux_synthetic_anime/config.json) uses 768 × 768 pixels, 20 steps, guidance 3.5 and a maximum sequence length of 256.

```sh
bash tianyi/platforms/MUXI_C500/flux_synthetic_anime/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the original 100 prompts and device seeds 42–141. The C500 detector scores single-object and two-object prompts separately, then averages the two accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_synthetic_anime
```
