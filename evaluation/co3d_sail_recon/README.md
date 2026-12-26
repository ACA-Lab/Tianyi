# CO3D relative camera pose with SAIL-Recon

The evaluator downloads eight views and camera annotations for each of 50
fixed CO3D scenes. It runs scenes in lexical order in a single process so
SAIL-Recon uses the camera token from the first scene throughout evaluation.
It averages AUC@30° equally by scene after scoring all 28 view pairs.
The archived AUC@30° was 0.959714 on C500 and 0.959048 on A100.
[CO3D evaluation subset](https://huggingface.co/datasets/Caesarrr/co3d_parquet/tree/387c4361b46213888fc97a48d97d77bdbe5373e9)

```sh
python3 -m evaluation.co3d_sail_recon.evaluate
```

Build the shared image and select a C500 render node.
[C500 inference](../../tianyi/platforms/MUXI_C500/sail_recon/README.md)

```sh
python3 -m evaluation.co3d_sail_recon.evaluate_MUXIC500
```
