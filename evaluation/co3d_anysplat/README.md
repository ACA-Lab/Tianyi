# AnySplat camera pose on CO3D

Both entry points download the same [CO3D test shards]. They select views 0, 2, 4 and 6 from each of the first ten [fixed scenes] and use seeds 42 through 51. The author scorer measures relative rotation and translation on all six pairs per scene and reports the mean AUC@30° in `metrics.json`.

Run on A100.

~~~sh
python3 -m evaluation.co3d_anysplat.evaluate --output-dir outputs/anysplat-a100
~~~

Run on MetaX C500 with the shared image built and `MUXI_RENDER_DEVICE` set.

~~~sh
python3 -m evaluation.co3d_anysplat.evaluate_MUXIC500 --output-dir outputs/anysplat-c500
~~~

Use `--score-only` with an existing output directory to score saved predictions.

[CO3D test shards]: https://huggingface.co/datasets/Caesarrr/co3d_parquet/tree/387c4361b46213888fc97a48d97d77bdbe5373e9
[fixed scenes]: ../co3d_pose/scenes.json
