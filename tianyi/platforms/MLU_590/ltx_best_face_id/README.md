# LTX Best Face ID on MLU590

LTX Best Face ID animates a portrait with an identity-conditioning adapter.
This workflow uses LTX-2.3 22B BF16, the Gemma 3 FP4 text encoder, and the
same eight-step schedule as the A100 workflow. It renders 121 frames at
768 × 768 and 24 fps. The runner downloads the pinned weights from Hugging
Face. [Face ID adapter](https://huggingface.co/Alissonerdx/LTX-Best-Face-ID/tree/dac8cc2dd6e3cec350810ff1336d04fc120e9561)

Example input · [portrait.jpg](../../../models/ltx_best_face_id/portrait.jpg)

```sh
tianyi/platforms/MLU_590/ltx_best_face_id/run.sh \
  --image /workspace/tianyi/models/ltx_best_face_id/portrait.jpg \
  --prompt 'A woman walking through a garden' \
  --seed 107 --output /outputs/generated.mp4
```

The evaluation downloads the publisher's reference portrait and scores
one clip across ten VBench dimensions. [Evaluation fixture](../../../../evaluation/ltx_best_face_id_vbench/fixture.json)

```sh
python3 evaluation/ltx_best_face_id_vbench/evaluate_MLU590.py --model ltx_best_face_id
```
