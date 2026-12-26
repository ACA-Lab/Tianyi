# OpenLRM Small on Ascend 910B

Reconstruct the [sample mug](../../../models/openlrm_obj_small/mug.png) with the [Hugging Face checkpoint](https://huggingface.co/zxhezexin/openlrm-small-obj-1.0).

```bash
bash tianyi/platforms/Ascend_910B/openlrm_obj_small/run.sh --image /workspace/tianyi/models/openlrm_obj_small/mug.png --output /outputs/mug.ply
```

Measure symmetric Chamfer distance on [GSO tableware](../../../../evaluation/gso_tableware/).

```bash
python3 -m evaluation.gso_tableware.evaluate_ascend910b --model openlrm_obj_small
```
