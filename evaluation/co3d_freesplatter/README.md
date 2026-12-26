# FreeSplatter-S CO3D evaluation

The benchmark uses view slots 0 and 4 from each of ten frozen CO3D scenes.
It reports the relative camera-pose AUC at 20 degrees using the larger of
the rotation and translation-direction errors for each pair.
[CO3D data export](https://huggingface.co/datasets/Caesarrr/co3d_parquet/tree/387c4361b46213888fc97a48d97d77bdbe5373e9)

```sh
python3 -m evaluation.co3d_freesplatter.evaluate --model freesplatter_scene
python3 -m evaluation.co3d_freesplatter.evaluate_MUXIC500 --model freesplatter_scene
```

[C500 inference setup](../../tianyi/platforms/MUXI_C500/freesplatter_scene/README.md)
