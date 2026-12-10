# OpenLRM Base

The 1.0 Objaverse checkpoint uses the original DINO ViT-B/16 encoder and a 224 × 224 input. On one A100 it predicts triplanes and extracts a colored mesh by marching cubes on a 384³ density grid at threshold 3. [Checkpoint](https://huggingface.co/zxhezexin/openlrm-base-obj-1.0/tree/64f8bc9c3ea6210027739b6e2ea2a54e3506997d) · [Author implementation](https://github.com/3DTopia/OpenLRM/tree/3108b6902d27912e1dcdce76970eab51436f5b21)

Example input · [mug.png](mug.png)

```sh
bash tianyi/models/openlrm_obj_base/run.sh --image /workspace/tianyi/models/openlrm_obj_base/mug.png --output /outputs/mesh.ply
python3 evaluation/gso_tableware/evaluate.py --model openlrm_obj_base
```

The recorded normalized symmetric Chamfer distance on the single GSO tableware object was **0.018074787341941886**. [Evaluation](../../../evaluation/gso_tableware/README.md)
