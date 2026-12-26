# OpenLRM Base on MLU590

OpenLRM predicts a colored mesh from one image. This entry uses the Objaverse 1.0 Base checkpoint, DINO ViT-B/16, a 224 × 224 input, and marching cubes on a
384³ grid with density threshold 3.
[Checkpoint](https://huggingface.co/zxhezexin/openlrm-base-obj-1.0/tree/64f8bc9c3ea6210027739b6e2ea2a54e3506997d)

## Inference

Example input · [mug.png](../../../models/openlrm_obj_base/mug.png)

```sh
bash tianyi/platforms/MLU_590/openlrm_obj_base/run.sh \
  --image /workspace/tianyi/models/openlrm_obj_base/mug.png --output /outputs/mesh.ply
```

## Evaluation

```sh
python3 evaluation/gso_tableware/evaluate_MLU590.py --model openlrm_obj_base
```

The benchmark combines the public GSO tableware rendering and foreground mask.
It aligns the predicted and reference surfaces and reports symmetric Chamfer
distance from 20,000 samples per mesh.
[GSO evaluation](../../../../evaluation/gso_tableware/README.md)
