# MASt3R relative pose on CO3D

The fixture picks four view pairs in each of ten frozen CO3D test scenes. Images serve as model inputs, and the calibrated cameras provide the reference poses. The scorer takes the larger of the rotation and translation-direction errors for each pair and averages histogram AUC at 30° across the ten scenes. [CO3D test data](https://huggingface.co/datasets/Caesarrr/co3d_parquet/tree/387c4361b46213888fc97a48d97d77bdbe5373e9) · [Frozen frames](images.json)

On A100, run the repository evaluator with the shared A100 runtime.

```sh
python3 -m evaluation.mast3r_co3d.evaluate
```

On MetaX C500, build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the same images and scores the same 40 pairs.

```sh
python3 -m evaluation.mast3r_co3d.evaluate_MUXIC500
```

The default C500 output is `outputs/mast3r_co3d_muxic500/`. [C500 inference](../../tianyi/platforms/MUXI_C500/mast3r/README.md)
