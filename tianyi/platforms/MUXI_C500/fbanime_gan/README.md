# FBAnimeGAN on MetaX C500

FBAnimeGAN generates 512 × 1024 full-body anime illustrations. The launcher uses
the published FP32 ONNX mapping and synthesis checkpoints, truncation 0.7 and
noise 0. On C500 the shared synthesis filter runs across the channel batches
using MACA's ONNX provider. The launcher downloads the original weights on first
use. [Published model](https://huggingface.co/skytnt/fbanime-gan/tree/79c6af6b789fb18533eb9885fc21680ee29d235e)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the allocated card's render node.

```bash
tianyi/platforms/MUXI_C500/fbanime_gan/run.sh --output-dir /outputs/fbanime_gan
```

The [distribution evaluation](../../../../evaluation/cc_anime_images/README.md)
uses seeds 42–141 and the 99 pinned CC anime illustrations.

```bash
python3 -m evaluation.cc_anime_images.evaluate_MUXIC500
```
