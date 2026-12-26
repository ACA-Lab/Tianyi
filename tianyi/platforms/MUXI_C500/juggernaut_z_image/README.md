# Juggernaut Z-Image V1 on MetaX C500

Juggernaut Z-Image V1 generates images from text prompts. C500 runs the
shared A100 ComfyUI graph with BF16 denoising, a CPU seed generator, 1024 × 1024
images, 35 res_multistep steps, the simple schedule and CFG 6. The first run
downloads the [checkpoint](https://huggingface.co/RunDiffusion/Juggernaut-Z-Image/tree/f0e9f8fabd6c0bc29d4d532bf03c25f229790167)
and [text encoder and VAE](https://huggingface.co/Comfy-Org/Z-Image/tree/94d47a468ec820d29a5dc09d4642539d76d49542).

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card's render node.

```bash
tianyi/platforms/MUXI_C500/juggernaut_z_image/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

[GenEval](../../../../evaluation/geneval/README.md) uses the same 100 prompts
and seeds 42–141 as A100. C500 scored 0.975 and A100 scored 0.95.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model juggernaut_z_image
```
