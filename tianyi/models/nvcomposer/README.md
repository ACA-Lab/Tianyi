# NVComposer

Generate a short spherical camera trajectory from two unposed images. The A100 launcher downloads the V0.1 checkpoint from Hugging Face and uses the archived 320 × 576, eight-step configuration. [Upstream code and license](https://github.com/TencentARC/NVComposer/tree/41a43ffb1c39585014ea7b0e46749862d2d9a43a) · [Checkpoint](https://huggingface.co/TencentARC/NVComposer)

```sh
bash tianyi/models/nvcomposer/run.sh \
  --images /outputs/view_a.jpg /outputs/view_b.jpg \
  --output /outputs/nvcomposer.mp4
```

NVComposer is licensed for academic, research and educational use. The cu124 image includes Tencent's license. [RealEstate10K diagnostic](../../../evaluation/nvcomposer_re10k/)
