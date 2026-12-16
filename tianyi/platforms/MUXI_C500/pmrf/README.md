# PMRF blind face restoration on MetaX C500

Posterior-Mean Rectified Flow (PMRF) restores detail in degraded face portraits. It takes a portrait as its only input. The C500 uses the [A100 configuration](../../../models/pmrf/config.json) with 50 flow steps in FP32 and computes 7 × 7 neighborhood attention with PyTorch.

## Inference

Build the shared image from the repository root. Set `MUXI_RENDER_DEVICE` to the render node for your assigned card. The first run downloads the [PMRF weights](https://huggingface.co/ohayonguy/PMRF_blind_face_image_restoration) from Hugging Face.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
TIANYI_ASSET_DIR=/path/to/portraits bash tianyi/platforms/MUXI_C500/pmrf/run.sh \
  --image /assets/degraded.png --seed 42 --output /outputs/restored.png
```

## Evaluation

The [face restoration benchmark](../../../../evaluation/pmrf_faces/README.md) recreates 50 degraded portraits and scores the restored images with the ImgEdit Judge.

```sh
python3 -m evaluation.pmrf_faces.evaluate_MUXIC500 --model pmrf
```
