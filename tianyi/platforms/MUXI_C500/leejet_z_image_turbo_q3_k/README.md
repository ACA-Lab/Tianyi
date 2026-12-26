# Leejet Z-Image-Turbo Q3_K on MetaX C500

Z-Image-Turbo generates an image from a text prompt. This version uses
[Leejet's Q3_K transformer](https://huggingface.co/leejet/Z-Image-Turbo-GGUF/tree/c61c0e422dc8b541b7548cf33a4ef8302b0f8085),
the [Qwen3-4B text encoder](https://huggingface.co/Comfy-Org/Z-Image/tree/94d47a468ec820d29a5dc09d4642539d76d49542/split_files/text_encoders)
and the [Z-Image-Turbo VAE](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6/vae).

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to one assigned render node. The first run
downloads all three weights. The [A100 workflow](../../../models/leejet_z_image_turbo_q3_k/workflow.json)
uses FP16 sampling, 50 Euler steps, the simple schedule and CFG 7.5
at 512 × 512. ComfyUI reserves 4 GiB of device memory on C500.

```sh
bash tianyi/platforms/MUXI_C500/leejet_z_image_turbo_q3_k/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images
with seeds 42–141. The CPU detector scores single-object and two-object
prompts separately, then averages the two accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model leejet_z_image_turbo_q3_k
```
