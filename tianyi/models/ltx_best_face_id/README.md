# LTX Best Face ID

Generate a 768 × 768 reference-conditioned clip on one A100. The first-pass workflow uses the LTX-2.3 22B BF16 checkpoint, Gemma 3 FP4 text encoder, dynamic LoRA at 0.6 and Face ID LoRA at 1.0. It generates 121 frames at 24 fps with the archived eight-step sigma schedule. [Face ID adapter](https://huggingface.co/Alissonerdx/LTX-Best-Face-ID/tree/dac8cc2dd6e3cec350810ff1336d04fc120e9561) · [Workflow](workflow.json)

Example input · [portrait.jpg](portrait.jpg)

```sh
tianyi/models/ltx_best_face_id/run.sh --image /workspace/tianyi/models/ltx_best_face_id/portrait.jpg \
  --prompt 'A woman walking through a garden' --seed 107 --output /outputs/generated.mp4
```

The evaluation downloads the publisher's portrait and scores one clip across ten VBench custom-input dimensions. The archived macro mean was **0.6249369213192504**. The score measures clip quality and prompt alignment. [Evaluation fixture](../../../evaluation/ltx_best_face_id_vbench/fixture.json)

```sh
python3 -m evaluation.ltx_best_face_id_vbench.evaluate
```
