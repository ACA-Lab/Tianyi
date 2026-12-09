# CO3D relative camera pose

[Dataset selection and metric rationale](../README.md#dataset-and-metric-summaries)

## Reproduce the evaluation

From the repository root, keep the same model and output directory across the two stages. The generation stage starts the model process for the frozen requests. The scoring stage consumes the saved outputs.

```sh
python3 evaluation/co3d_pose/evaluate.py --model vggt_1b --generate-only
python3 evaluation/co3d_pose/evaluate.py --model vggt_1b --score-only
```

- Model launcher and inference profile [`run.sh`](../../tianyi/models/vggt_1b/run.sh) · `a100-cu124-vggt`
- Evaluation and scoring [`evaluate.py`](evaluate.py) · [`score.py`](score.py) · `a100-cu124-vggt` scoring profile
- Image versions and runtime dependencies [Docker recipes](../../dockerfiles/README.md) · [Profile configuration](../../scripts/a100_profiles.conf)

VGGT is GPU-resident. The evaluator loads it once and processes scenes sequentially with eight views per request. Independent scoring reads the saved camera predictions and loads no model weights.

## Archived protocol and outputs

The evaluator downloads six test shards from the frozen eight-view CO3D export on Hugging Face. The scene list selects the 50 sequences in the recorded A100 run. Each sequence contains the original JPEGs and their PyTorch3D camera annotations in matching frame order. [CO3D data](https://huggingface.co/datasets/Caesarrr/co3d_parquet/tree/387c4361b46213888fc97a48d97d77bdbe5373e9) · [Scene selection](scenes.json)

The scorer converts ground truth to OpenCV coordinates and forms all 28 unordered view pairs per scene. For each pair it takes the larger of the relative rotation and translation angular errors. AUC@30° averages the cumulative fraction across 30 one-degree bins. Each scene receives equal weight in the final score. The per-scene scores and the camera matrices are saved under the output directory. [Author’s pose metric](https://github.com/facebookresearch/vggt/blob/4b8be14b574b58c91ecd699122daf3d8004901d4/evaluation/test_co3d.py)

```sh
python3 evaluation/co3d_pose/evaluate.py --model vggt_1b
```
