# CO3D relative camera pose

The evaluator downloads six test shards from the frozen eight-view CO3D export on Hugging Face. The scene list selects the 50 sequences in the recorded A100 run. Each sequence contains the original JPEGs and their PyTorch3D camera annotations in matching frame order. [CO3D data](https://huggingface.co/datasets/Caesarrr/co3d_parquet/tree/387c4361b46213888fc97a48d97d77bdbe5373e9) · [Scene selection](scenes.json)

The scorer converts ground truth to OpenCV coordinates and forms all 28 unordered view pairs per scene. For each pair it takes the larger of the relative rotation and translation angular errors. AUC@30° averages the cumulative fraction across 30 one-degree bins. Each scene receives equal weight in the final score. The per-scene scores and the camera matrices are saved under the output directory. [Author’s pose metric](https://github.com/facebookresearch/vggt/blob/4b8be14b574b58c91ecd699122daf3d8004901d4/evaluation/test_co3d.py)

```sh
python3 evaluation/co3d_pose/evaluate.py --model vggt_1b
```

Fast3R uses the same CO3D scenes and camera annotations and runs its author's CPU pose scorer. Set `MUXI_RENDER_DEVICE` for the C500 run.

```sh
# NVIDIA A100
python3 -m evaluation.co3d_fast3r.evaluate --model fast3r

# MetaX C500
python3 -m evaluation.co3d_fast3r.evaluate_MUXIC500
```

VGGT saves its C500 pose scores in `outputs/vggt_1b/co3d_pose_muxic500/metrics.json`.

On C500, build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. VGGT uses the same eight-view inputs, BF16 forward pass and per-scene scoring as A100. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```sh
python3 -m evaluation.co3d_pose.evaluate_MUXIC500 --model vggt_1b
```
