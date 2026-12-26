# OpenLRM Large on MLU590

OpenLRM predicts a colored mesh from one image. This entry uses the Objaverse 1.0 Large checkpoint, DINO ViT-B/16, a 224 × 224 input, and marching cubes on a
384³ grid with density threshold 3.
[Checkpoint](https://huggingface.co/zxhezexin/openlrm-large-obj-1.0/tree/6e3fcc1d3e18652511caf4199b09c14d6befb8a3)

## Inference

Example input · [mug.png](../../../models/openlrm_obj_large/mug.png)

```sh
bash tianyi/platforms/MLU_590/openlrm_obj_large/run.sh \
  --image /workspace/tianyi/models/openlrm_obj_large/mug.png --output /outputs/mesh.ply
```

## Evaluation

```sh
python3 evaluation/gso_tableware/evaluate_MLU590.py --model openlrm_obj_large
```

The benchmark combines the public GSO tableware rendering and foreground mask.
It aligns the predicted and reference surfaces and reports symmetric Chamfer
distance from 20,000 samples per mesh.
[GSO evaluation](../../../../evaluation/gso_tableware/README.md)
