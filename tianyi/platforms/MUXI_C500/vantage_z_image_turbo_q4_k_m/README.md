# Vantage Z-Image-Turbo Q4_K_M on MetaX C500

Z-Image-Turbo generates images from text. The [shared Diffusers loader](../../../models/z_image_checkpoint.py)
combines [Vantage's Q4_K_M transformer](https://huggingface.co/vantagewithai/Z-Image-Turbo-GGUF/tree/7702bb9a83c24f98204f449ead8858b7afab63c3)
with the [official text encoder and VAE](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6).
It uses BF16 compute and offloads components to the CPU between calls.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run
downloads the weights from Hugging Face. Both platforms use the
[same settings](../../../models/vantage_z_image_turbo_q4_k_m/config.json)
of 1024 × 1024, nine FlowMatch Euler steps and guidance 0.

```sh
bash tianyi/platforms/MUXI_C500/vantage_z_image_turbo_q4_k_m/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Generate and score one image per prompt for the first 100
[GenEval prompts](../../../../evaluation/geneval/README.md).
Both platforms use a device generator with seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model vantage_z_image_turbo_q4_k_m
```
