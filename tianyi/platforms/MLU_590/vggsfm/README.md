# VGGSfM on MLU590

[VGGSfM](https://github.com/facebookresearch/vggsfm) reconstructs COLMAP
cameras and sparse points from a group of overlapping images. This runner
uses the [official v2 checkpoint](https://huggingface.co/facebook/VGGSfM/tree/643a1eb2069dad9b4cff071960323542477272e3),
FP16 autocast, DINOv2, ALIKED and PoseLib.

The runner downloads the
checkpoint and ALIKED weights on first use and writes the reconstruction to
`outputs/vggsfm/sparse/`.

Example input · [scene](../../../models/vggsfm/scene/)

```bash
docker build -t tianyi:mlu590-comfyui -f dockerfiles/Dockerfile_MLU590 dockerfiles
bash tianyi/platforms/MLU_590/vggsfm/run.sh \
  --scene /workspace/tianyi/models/vggsfm/scene --output-dir /outputs/vggsfm
```

```bash
python3 evaluation/co3d_vggsfm/evaluate_MLU590.py --model vggsfm
```

The evaluator downloads the fixed [CO3D split](https://huggingface.co/datasets/Caesarrr/co3d_parquet/tree/387c4361b46213888fc97a48d97d77bdbe5373e9)
and runs 50 scenes with eight views each. Its `outputs/vggsfm/co3d/metrics.json`
records the pose AUC@30° and the number of scenes with all views registered.
