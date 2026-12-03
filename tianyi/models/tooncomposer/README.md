# ToonComposer

[ToonComposer](https://github.com/TencentARC/ToonComposer) colors sketches and interpolates between keyframes using a source image and a text prompt. The 480p route uses one A100 and downloads the [ToonComposer checkpoint](https://huggingface.co/TencentARC/ToonComposer) and [Wan2.1 I2V 14B base](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P) from Hugging Face. CUDA 12.4 and the Python dependencies come from `Dockerfile_a100_cu124`.

Put the source image and sketches in `outputs/` and run:

```bash
GPU_ID=0 tianyi/models/tooncomposer/run.sh \
  --image /outputs/start.png --sketch 16 /outputs/sketch.png \
  --prompt "A girl and a silver-haired boy plant a huge flower. Anime. High quality." \
  --output-dir /outputs/tooncomposer
```

Sketch indices are zero-based. The output directory contains the MP4 and lossless PNGs at the conditioned frames. See [showcase evaluation](../../../evaluation/tooncomposer_showcase/) for the three-clip run.
