# Beyond Reality Super Z-Image 3.0 BF16 on MetaX C500

Beyond Reality Super Z-Image generates images from text. C500 uses the
[A100 workflow](../../../models/beyond_reality_z_image/workflow.json) at
768 × 1024 with BF16 weights, 12 Euler steps, the simple schedule, CFG 1
and a shift of 3.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run
downloads the [checkpoint](https://huggingface.co/Nurburgring/BEYOND_REALITY_Z_IMAGE/tree/86c0558acf83072afa3183b10beecda083dece37),
[Qwen text encoder](https://huggingface.co/Comfy-Org/Z-Image/tree/94d47a468ec820d29a5dc09d4642539d76d49542/split_files/text_encoders)
and [VAE](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6/vae).

```bash
tianyi/platforms/MUXI_C500/beyond_reality_z_image/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. C500 scored 0.950 and A100 scored 0.925.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model beyond_reality_z_image
```
