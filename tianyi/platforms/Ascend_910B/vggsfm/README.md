# VGGSfM on Ascend 910B

Put the views in a scene’s `images/` directory. VGGSfM downloads the [v2 weights](https://huggingface.co/facebook/VGGSfM/tree/643a1eb2069dad9b4cff071960323542477272e3) and writes a sparse COLMAP reconstruction.

```sh
bash tianyi/platforms/Ascend_910B/vggsfm/run.sh --scene /workspace/tianyi/models/vggsfm/scene --output-dir /outputs/vggsfm
python3 evaluation/co3d_vggsfm/evaluate_ascend910b.py --model vggsfm
```

The evaluator downloads 50 [CO3D scenes](https://huggingface.co/datasets/Caesarrr/co3d_parquet/tree/387c4361b46213888fc97a48d97d77bdbe5373e9). All eight views registered in 49 scenes, with a mean AUC@30 of 0.9276.
