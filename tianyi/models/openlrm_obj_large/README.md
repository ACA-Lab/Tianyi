# OpenLRM Large

The 1.0 Objaverse checkpoint uses the original DINO ViT-B/16 encoder and a 224 × 224 input. On one A100 it predicts triplanes and extracts a colored mesh by marching cubes on a 384³ density grid at threshold 3. [Checkpoint](https://huggingface.co/zxhezexin/openlrm-large-obj-1.0/tree/6e3fcc1d3e18652511caf4199b09c14d6befb8a3) · [Author implementation](https://github.com/3DTopia/OpenLRM/tree/3108b6902d27912e1dcdce76970eab51436f5b21)

## Inference

The first run downloads the weights from Hugging Face. Try the included [mug](mug.png).

```sh
bash tianyi/models/openlrm_obj_large/run.sh --image /workspace/tianyi/models/openlrm_obj_large/mug.png --output /outputs/mesh.ply
```

## Evaluation

The [GSO evaluator](../../../evaluation/gso_tableware/README.md) combines the tableware rendering
with its foreground mask and compares the reconstructed surface with the scan.
Lower symmetric Chamfer-L1 is better.

```sh
python3 evaluation/gso_tableware/evaluate.py --model openlrm_obj_large
```
