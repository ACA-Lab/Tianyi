# XLabs FLUX ControlNet Depth v3 on MetaX C500

XLabs Depth v3 guides FLUX.1-dev with a depth map derived from a reference
image by DPT Hybrid MiDaS. C500 shares the A100 pipeline and produces
512 × 512 images in BF16 with 12 steps, guidance 4, true guidance 3
and ControlNet strength 0.8.
[ControlNet](https://huggingface.co/XLabs-AI/flux-controlnet-depth-v3/tree/d946476a271141641dd66159711a91c154317c70) · [FLUX.1-dev](https://modelscope.cn/models/AI-ModelScope/FLUX.1-dev) · [MiDaS](https://huggingface.co/Intel/dpt-hybrid-midas/tree/11eaf7a1cf4bd70740697dbc216f98980c0aeb03)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node.
The launcher downloads the model weights on first use.

Example input · [bench.jpg](../../../models/xlabs_flux_controlnet_depth_v3/bench.jpg)

```sh
bash tianyi/platforms/MUXI_C500/xlabs_flux_controlnet_depth_v3/run.sh \
  --image /workspace/tianyi/models/xlabs_flux_controlnet_depth_v3/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/xlabs_flux_controlnet_depth_v3/bench.png
```

GenEval downloads the matched COCO validation images and reconstructs
the two-photo composites. The inference launcher estimates depth
from each reference before generating the 100 images. Both C500 and
the A100 reference scored **0.83125** with the same evaluator.
[GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xlabs_flux_controlnet_depth_v3
```
