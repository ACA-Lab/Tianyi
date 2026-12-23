# OpenLRM Mix-Large

The 1.1 mixed-data checkpoint includes its DINOv2 encoder and expects a 448 × 448 input. On one A100 it predicts triplanes and extracts a colored mesh by marching cubes on a 384³ density grid at threshold 3. [Checkpoint](https://huggingface.co/zxhezexin/openlrm-mix-large-1.1/tree/43d96c7a206ab2a6be5ff8352e786cce2325da83) · [Author implementation](https://github.com/3DTopia/OpenLRM/tree/3108b6902d27912e1dcdce76970eab51436f5b21)

## Inference

The first run downloads the weights from Hugging Face. Try the included [mug](mug.png).

```sh
bash tianyi/models/openlrm_mix_large/run.sh --image /workspace/tianyi/models/openlrm_mix_large/mug.png --output /outputs/mesh.ply
```

## Evaluation

The [GSO evaluator](../../../evaluation/gso_tableware/README.md) combines the tableware rendering
with its foreground mask and compares the reconstructed surface with the scan.
Lower symmetric Chamfer-L1 is better.

```sh
python3 evaluation/gso_tableware/evaluate.py --model openlrm_mix_large
```
