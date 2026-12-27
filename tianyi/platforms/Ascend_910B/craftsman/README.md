# CraftsMan v1.5 on Ascend 910B

The runner downloads the [checkpoint](https://huggingface.co/craftsman3d/craftsman) and encoder configs from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/craftsman/run.sh \
    --image /workspace/tianyi/models/craftsman/mug.png --output /outputs/mug.obj
```

The [GSO benchmark](../../../../evaluation/gso_craftsman/) reconstructs 30 objects and scores the 27 with registered scans.

```bash
python3 -m evaluation.gso_craftsman.evaluate_ascend910b
```
