# OpenFree FLUX Ghibli on MetaX C500

[OpenFree FLUX Ghibli](https://huggingface.co/openfree/flux-chatgpt-ghibli-lora) is a LoRA for generating hand-drawn illustrations with FLUX.1-dev. The pipeline loads BF16 weights and offloads idle components to the CPU.

## Inference

Build the shared image from the repository root and set `MUXI_RENDER_DEVICE` to your card's render node. The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the LoRA from Hugging Face.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/openfree_flux_ghibli/run.sh \
  --prompt 'A cat on a windowsill overlooking a seaside town' \
  --seed 42 --output /outputs/cat.png
```

The [A100 configuration](../../../models/openfree_flux_ghibli/config.json) generates one 512 × 512 image with 20 FlowMatch Euler steps, guidance 3.5 and a maximum sequence length of 256.

## Evaluation

Follow the [GenEval setup](../../../../evaluation/geneval/README.md) for prompts and detector weights. This command generates images for the first 100 prompts with seeds 42–141 and scores them on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_ghibli
```
