# ShapeR on MUXI C500

[ShapeR](https://github.com/facebookresearch/ShapeR) reconstructs a 3D mesh from multiple camera views, a point cloud and a caption. The C500 adapter uses PyTorch for the sparse point encoder and keeps the author's BF16 denoiser and mesh decoder.

## Inference

Build the shared image from the repository root and set `MUXI_RENDER_DEVICE` to your allocated card. Place a trusted ShapeR sample in `outputs/object.pkl`. The launcher downloads [ShapeR](https://huggingface.co/facebook/ShapeR) and [T5](https://huggingface.co/google/t5-v1_1-xl) from Hugging Face and the CLIP text encoder from ModelScope.

```bash
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
tianyi/platforms/MUXI_C500/shaper/run.sh --input /outputs/object.pkl --output-dir /outputs/shaper
```

## Evaluation

The [geometry benchmark](../../../../evaluation/shaper_geometry/) uses one public lemon scene. For the paired run, draw the initial noise on an A100 and share the same `outputs` directory with the C500 host. Standalone inference uses the C500 random stream.

```bash
# A100
python3 -m evaluation.shaper_geometry.evaluate_MUXIC500 --prepare
# C500
python3 -m evaluation.shaper_geometry.evaluate_MUXIC500
```
