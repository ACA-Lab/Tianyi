# XLabs FLUX ControlNet HED v3 on MetaX C500

XLabs HED v3 guides FLUX.1-dev with edges detected in a reference image.
C500 shares the A100 pipeline and generates 512 × 512 images in BF16
with 12 steps, guidance 4, true guidance 3 and ControlNet strength 0.8.
[ControlNet](https://huggingface.co/XLabs-AI/flux-controlnet-hed-v3/tree/d1f0a6313e162212e8e9271ff41ebaa1d42f49f7) ·
[FLUX.1-dev](https://modelscope.cn/models/AI-ModelScope/FLUX.1-dev) ·
[HED detector](https://huggingface.co/lllyasviel/Annotators/tree/982e7edaec38759d914a963c48c4726685de7d96)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned card's render node. The launcher downloads
the weights on first use.

Example input · [bench.jpg](../../../models/xlabs_flux_controlnet_hed_v3/bench.jpg)

```sh
tianyi/platforms/MUXI_C500/xlabs_flux_controlnet_hed_v3/run.sh \
  --image /workspace/tianyi/models/xlabs_flux_controlnet_hed_v3/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

[GenEval](../../../../evaluation/geneval/README.md) downloads the matched
COCO images and rebuilds the same reference composites as A100. The HED
detector runs on the reference before each image is generated. On the
100-image evaluation, C500 scored 0.59375 and A100 scored 0.56875.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xlabs_flux_controlnet_hed_v3
```
