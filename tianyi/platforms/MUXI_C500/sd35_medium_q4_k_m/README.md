# Stable Diffusion 3.5 Medium Q4_K_M on MetaX C500

[Stable Diffusion 3.5 Medium Q4_K_M](https://huggingface.co/city96/stable-diffusion-3.5-medium-gguf) generates 1024 × 1024 images from text on one C500. The [A100 workflow](../../../models/sd35_medium_q4_k_m/workflow.json) uses 28 Euler steps on the simple schedule, CFG 4.5 and shift 3.

## Inference

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your card's render node. Accept the [SD3.5 Large license](https://huggingface.co/stabilityai/stable-diffusion-3.5-large) and set `HF_TOKEN` for CLIP-G and the VAE. The launcher also downloads the city96 checkpoint, [CLIP-L and T5-XXL](https://huggingface.co/comfyanonymous/flux_text_encoders) on first use.

```sh
bash tianyi/platforms/MUXI_C500/sd35_medium_q4_k_m/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/sd35_medium_q4_k_m/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts with seeds 42–141. C500 and A100 both scored **0.86875**, with 79/80 single-object and 15/20 two-object images correct.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd35_medium_q4_k_m
```
