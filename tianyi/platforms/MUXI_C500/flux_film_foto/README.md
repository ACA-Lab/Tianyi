# FLUX Film Foto on MetaX C500

[Film Foto](https://huggingface.co/alvdansen/flux_film_foto) adds a film photography look to FLUX.1-dev. The pipeline loads the LoRA at its default strength of 1.0 and offloads idle components to the CPU.

## Inference

Build the shared image from the repository root. Set `MUXI_RENDER_DEVICE` to your assigned render node. The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the LoRA from Hugging Face.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/flux_film_foto/run.sh \
  --prompt 'a gray day with Mount Fuji in the distance, flmft photo style' \
  --seed 42 --output /outputs/fuji.png
```

The [A100 configuration](../../../models/flux_film_foto/config.json) uses 512 × 512 images, 20 FlowMatch Euler steps, guidance 3.5 and a maximum sequence length of 256. C500 uses a 23-bit phase for the initial noise and accumulates residuals in FP32 within each transformer stack. Weights and normalization inputs stay in BF16.

## Evaluation

Follow the [GenEval setup](../../../../evaluation/geneval/README.md) for prompts and detector weights. The default run uses the first 100 prompts verbatim, generates one image per prompt with seeds 42–141 and scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_film_foto
```
