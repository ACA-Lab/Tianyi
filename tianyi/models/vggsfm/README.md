# VGGSfM

VGGSfM reconstructs COLMAP cameras and sparse points from a directory of images. The A100 run used the v2 checkpoint, FP16 inference, DINOv2, ALIKED and PoseLib. [Author code](https://github.com/facebookresearch/vggsfm/tree/e1d9d2eb2b3575525792206fb94b2c749c58dc50) · [Model weights and license](https://huggingface.co/facebook/VGGSfM/tree/643a1eb2069dad9b4cff071960323542477272e3)

Example input · [scene](scene/)

```bash
bash tianyi/models/vggsfm/run.sh --scene /workspace/tianyi/models/vggsfm/scene --output-dir /outputs/vggsfm
python3 evaluation/co3d_vggsfm/evaluate.py --model vggsfm
```

The archived AUC@30 mean is **0.9228862973760934** across 49 complete scenes. Scene `482_68937_133926` registered seven of eight views and was excluded from the mean. Each complete scene contributes 28 unordered pairs. [Frozen CO3D data export](https://huggingface.co/datasets/Caesarrr/co3d_parquet/tree/387c4361b46213888fc97a48d97d77bdbe5373e9)
