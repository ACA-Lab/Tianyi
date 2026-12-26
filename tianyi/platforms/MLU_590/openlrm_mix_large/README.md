# OpenLRM Mix-Large on MLU590

OpenLRM predicts a colored mesh from one image. This entry uses the 1.1 Mix-Large checkpoint, DINOv2 ViT-B/14, a 448 × 448 input, and marching cubes on a
384³ grid with density threshold 3.
[Checkpoint](https://huggingface.co/zxhezexin/openlrm-mix-large-1.1/tree/43d96c7a206ab2a6be5ff8352e786cce2325da83)

## Inference

Example input · [mug.png](../../../models/openlrm_mix_large/mug.png)

```sh
bash tianyi/platforms/MLU_590/openlrm_mix_large/run.sh \
  --image /workspace/tianyi/models/openlrm_mix_large/mug.png --output /outputs/mesh.ply
```

## Evaluation

```sh
python3 evaluation/gso_tableware/evaluate_MLU590.py --model openlrm_mix_large
```

The benchmark combines the public GSO tableware rendering and foreground mask.
It aligns the predicted and reference surfaces and reports symmetric Chamfer
distance from 20,000 samples per mesh.
[GSO evaluation](../../../../evaluation/gso_tableware/README.md)
