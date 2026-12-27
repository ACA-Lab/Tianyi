# Sat3DGen on Ascend 910B

The runner downloads [Sat3DGen](https://huggingface.co/qian43/Sat3DGen) and writes `prediction.npz` and `pred_satrgb.png`.

```bash
bash tianyi/platforms/Ascend_910B/sat3dgen/run.sh \
    --image /workspace/tianyi/models/sat3dgen/synthetic-overhead.png
```

Measure aligned MAE and RMSE on the [VIGOR Seattle tile](../../../../evaluation/sat3dgen_dsm/). The evaluator fetches the tile and reference heights from Hugging Face.

```bash
python3 -m evaluation.sat3dgen_dsm.evaluate_ascend910b
```
