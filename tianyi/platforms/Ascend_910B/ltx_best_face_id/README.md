# LTX Best Face ID on Ascend 910B

Save a portrait as `outputs/portrait.jpg`. The runner downloads the [Face ID adapter](https://huggingface.co/Alissonerdx/LTX-Best-Face-ID) and [base weights](../../../models/ltx_best_face_id/config.json) to generate a 121-frame clip at 24 fps.

```sh
bash tianyi/platforms/Ascend_910B/ltx_best_face_id/run.sh --image /outputs/portrait.jpg \
  --prompt 'A woman walks through a garden.' --seed 107 --output /outputs/generated.mp4
```

Run ten VBench checks on the [publisher's example](../../../../evaluation/ltx_best_face_id_vbench/fixture.json).

```sh
python3 -m evaluation.ltx_best_face_id_vbench.evaluate_ascend910b
```
