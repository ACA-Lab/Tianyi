# VGGSfM on MetaX C500

[VGGSfM](https://github.com/facebookresearch/vggsfm) estimates camera poses and
a sparse 3D point cloud from photos of the same scene. The runner loads the
[VGGSfM v2 weights](https://huggingface.co/facebook/VGGSfM) from Hugging Face
and uses DINOv2, ALIKED and PoseLib. Both platforms run in FP16. The first
ALIKED convolution on C500 accumulates the 27 products in the same order
as the A100 implementation. If a refined focal length is nonpositive,
VGGSfM falls back to the prior camera estimate before calling COLMAP again.

## Inference

[Build the shared image](../README.md#setup) and set
`MUXI_RENDER_DEVICE` to the assigned render node. Run from the repository root.

Example input · [scene](../../../models/vggsfm/scene/)

```sh
bash tianyi/platforms/MUXI_C500/vggsfm/run.sh \
  --scene /workspace/tianyi/models/vggsfm/scene --output-dir /outputs/vggsfm
```

The COLMAP reconstruction is in `outputs/vggsfm/sparse/`.

## Evaluation

Run the [CO3D evaluation](../../../../evaluation/co3d_vggsfm/README.md)
to reconstruct 50 scenes with eight views each and report pose AUC at 30°.

```sh
python3 -m evaluation.co3d_vggsfm.evaluate_MUXIC500 --model vggsfm
```
