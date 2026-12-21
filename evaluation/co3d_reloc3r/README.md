# CO3D relative camera pose evaluation for Reloc3r

The benchmark downloads the public CO3D Parquet test split and takes the first 25 scenes in the frozen selection. It scores all 28 unordered pairs from the eight views in each scene. The reported AUC@20° gives each scene equal weight. [CO3D test split](https://huggingface.co/datasets/Caesarrr/co3d_parquet/tree/387c4361b46213888fc97a48d97d77bdbe5373e9)

On MetaX C500, build the shared image and set `MUXI_RENDER_DEVICE` to the allocated card before running evaluation. The evaluator writes the predictions to `poses/` and the aggregate and per-scene results to `metrics.json` under `outputs/reloc3r_512/co3d_reloc3r_muxic500/` by default. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```sh
python3 -m evaluation.co3d_reloc3r.evaluate_MUXIC500 --model reloc3r_512
```
