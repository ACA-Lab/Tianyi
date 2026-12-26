# OpenLRM Mix-Large on Ascend 910B

Reconstruct the [sample mug](../../../models/openlrm_mix_large/mug.png) with the [Hugging Face checkpoint](https://huggingface.co/zxhezexin/openlrm-mix-large-1.1).

```bash
bash tianyi/platforms/Ascend_910B/openlrm_mix_large/run.sh --image /workspace/tianyi/models/openlrm_mix_large/mug.png --output /outputs/mug.ply
```

Measure symmetric Chamfer distance on [GSO tableware](../../../../evaluation/gso_tableware/).

```bash
python3 -m evaluation.gso_tableware.evaluate_ascend910b --model openlrm_mix_large
```
