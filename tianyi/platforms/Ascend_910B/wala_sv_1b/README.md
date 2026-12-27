# WaLa-SV-1B on Ascend 910B

The runner downloads [Autodesk's checkpoint](https://huggingface.co/ADSKAILab/WaLa-SV-1B), which includes the DINOv2 encoder. The Autodesk Non-Commercial License applies.

```bash
bash tianyi/platforms/Ascend_910B/wala_sv_1b/run.sh \
    --image /workspace/tianyi/models/wala_sv_1b/mug.png --output /outputs/mug.obj
```

The [GSO evaluation](../../../../evaluation/gso_wala/) downloads five views and their reference meshes. It uses seed 42, guidance 1.8 and five steps per object.

```bash
python3 -m evaluation.gso_wala.evaluate_ascend910b
```
