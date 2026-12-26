# NVComposer on C500

[NVComposer](https://github.com/TencentARC/NVComposer) generates new views from two images without camera poses. The launcher downloads the [V0.1 checkpoint](https://huggingface.co/TencentARC/NVComposer) and follows a spherical camera path for 14 views at 6 fps. The model uses FP16 and runs eight DDIM steps at 320 × 576.

The MACA implementation computes attention scores in FP32. At the full 40 × 72 latent resolution it accumulates the text and image branches in FP32 before returning to FP16. Multi-view attention processes 1,024 queries at a time.

Example inputs · [view_a.jpg](../../../models/nvcomposer/view_a.jpg) · [view_b.jpg](../../../models/nvcomposer/view_b.jpg)

```sh
bash tianyi/platforms/MUXI_C500/nvcomposer/run.sh \
  --images /workspace/tianyi/models/nvcomposer/view_a.jpg \
           /workspace/tianyi/models/nvcomposer/view_b.jpg \
  --output /outputs/nvcomposer.mp4
```

The [RealEstate10K evaluation](../../../../evaluation/nvcomposer_re10k/README.md) compares the 14 views with three held-out frames from one scene. Unpaired KID was **0.108637** on C500 and **0.110853** on A100.

```sh
python3 -m evaluation.nvcomposer_re10k.evaluate_MUXIC500 --model nvcomposer
```

The image includes the upstream license for academic, research and educational use.
