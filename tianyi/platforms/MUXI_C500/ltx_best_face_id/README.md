# LTX Best Face ID on MetaX C500

LTX Best Face ID animates a person from a reference portrait. The first-pass
workflow uses the BF16 LTX-2.3 22B checkpoint, dynamic LoRA at 0.6 and the
Face ID LoRA at 1.0. It generates 121 frames with audio at 768 × 768 and
24 fps using the eight-step schedule.

Select a render node and use the shared C500 image.

Example input · [portrait.jpg](../../../models/ltx_best_face_id/portrait.jpg)

```sh
tianyi/platforms/MUXI_C500/ltx_best_face_id/run.sh \
  --image /workspace/tianyi/models/ltx_best_face_id/portrait.jpg \
  --prompt 'A woman walking through a garden' \
  --seed 107 --output /outputs/ltx_best_face_id/sample.mp4
```

The launcher downloads the published checkpoints.
[Face ID adapter](https://huggingface.co/Alissonerdx/LTX-Best-Face-ID/tree/dac8cc2dd6e3cec350810ff1336d04fc120e9561) · [LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3)

```sh
python3 -m evaluation.ltx_best_face_id_vbench.evaluate_MUXIC500
```

The evaluator downloads the publisher's portrait and scores the clip across
ten VBench custom-input dimensions for video quality and prompt alignment.
[Evaluation](../../../../evaluation/ltx_best_face_id_vbench/README.md)
