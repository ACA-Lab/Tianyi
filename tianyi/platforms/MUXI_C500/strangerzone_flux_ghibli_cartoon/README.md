# FLUX Ghibli Cartoon LoRA on MetaX C500

[StrangerZone's LoRA](https://huggingface.co/strangerzonehf/Ghibli-Flux-Cartoon-LoRA)
gives FLUX.1-dev a hand-painted cartoon style. The first run downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the adapter from Hugging Face. The [configuration](config.json)
uses the author's recommended 1280 × 832 canvas and 30 steps in BF16.

## Generate an image

Set `MUXI_RENDER_DEVICE` to your assigned render node. From the repository
root, build the shared image once. Include `Ghibli Art` in your prompt to
activate the style.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/strangerzone_flux_ghibli_cartoon/run.sh \
  --prompt 'Ghibli Art, a mountain village after the rain' \
  --seed 42 --output /outputs/strangerzone_flux_ghibli_cartoon/village.png
```

## Evaluate

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#flux-ghibli-cartoon-lora)
uses the first 100 prompts unchanged, one image per prompt and CPU seeds
42–141. The adapter stays at strength 1 with guidance 3.5 and a 512-token
T5 limit.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model strangerzone_flux_ghibli_cartoon
```
