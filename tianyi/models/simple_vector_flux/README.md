# Simple Vector Flux v2

[Simple Vector Flux v2](https://huggingface.co/renderartist/simplevectorflux/tree/d3657a8b612a726c234b17ced8cffc052dc6c99a) draws flat illustrations with clean outlines. The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) and the LoRA. Use `v3ct0r, vector` in custom prompts to activate the style.

## Inference

Run from the repository root. The A100 computes in BF16. Model CPU offload moves each component to the device when needed. Sampling uses 20 FlowMatch Euler steps, guidance 3.5 and 512 × 512 output.

```sh
bash tianyi/models/simple_vector_flux/run.sh --prompt 'v3ct0r, vector, a red fox on a white background' --seed 42 --output /outputs/simple_vector_flux.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/) uses the first 100 prompts unchanged and device seeds 42–141. The Diffusers 0.36.0 run scored 0.88125 (77/80 single objects and 16/20 object pairs).

```sh
python3 evaluation/geneval/evaluate.py --model simple_vector_flux
```
