# TryOffAnyone on Ascend 910B

[TryOffAnyone](https://huggingface.co/ixarchakos/tryOffAnyone) extracts a garment from a photo and an aligned clothing mask.

```bash
bash tianyi/platforms/Ascend_910B/tryoffanyone/run.sh \
    --image /workspace/tianyi/models/tryoffanyone/avatar.png \
    --mask /workspace/tianyi/models/tryoffanyone/avatar-garment-mask.png \
    --output /outputs/garment.png
```

[Evaluation](../../../../evaluation/tryoffanyone/) pairs 50 VITON-HD photos with the author's masks and garment references.

```bash
python3 -m evaluation.tryoffanyone.evaluate_ascend910b --model tryoffanyone
```
