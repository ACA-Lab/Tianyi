# HunyuanVideo Cartoon LoRA

Cartoon applies its rank-64 adapter to 240 transformer layers at scale 1. The one-A100 run used the native BF16 HunyuanVideo pipeline with CPU offload, 35 steps, flow shift 7 and embedded guidance 6. The configured text encoders are the prepared Llama and CLIP checkpoint files used by the run. Each clip has 33 frames at 512 × 320 and 24 fps. [Target LoRA](https://huggingface.co/strangerzonehf/Hunyuan-t2v-Cartoon-LoRA/tree/f39d8cfbd24ee6b223016994e8b2ad7e5a2ddd76) · [Base checkpoint](https://huggingface.co/tencent/HunyuanVideo/tree/6204ad6aea1a77ff5aba337c88278bb9500eb37d) · [Text encoders](https://huggingface.co/FastVideo/FastHunyuan/tree/7113d8031b751b8734bdc08d60d2cbe27b16dca2)

```sh
bash tianyi/models/hunyuan_cartoon_lora/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/hunyuan_cartoon_lora/sample.mp4
```

Run `M001981-cartoon-vbench15-20261124` decoded all 15 videos. The 16-dimension VBench mean was **0.557997** under the 33-frame, one-video-per-prompt proxy. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model hunyuan_cartoon_lora
```
