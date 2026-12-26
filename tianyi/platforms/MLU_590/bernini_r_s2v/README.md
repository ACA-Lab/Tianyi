# Bernini-R-S2V on MLU590

[Bernini-R-S2V](https://huggingface.co/rzgar/Bernini-R-S2V) animates a
portrait from speech. An RGBA mask selects the speaker. The high-noise
and low-noise models each run two DPM++ 2M SDE steps at CFG 1. The
[A100 workflow](../../../models/bernini_r_s2v/workflow.json) fixes the
output at 81 frames, 720 × 480 and 24 fps.

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
Make the speaker's
face transparent in the mask. The first run downloads both FP16 models,
the text and audio encoders and the VAE from Hugging Face.

Example inputs · [portrait.jpg](../../../models/bernini_r_s2v/portrait.jpg) · [portrait-speaker-mask.png](../../../models/bernini_r_s2v/portrait-speaker-mask.png) · [sample-speech.wav](../../../models/bernini_r_s2v/sample-speech.wav)

```bash
bash tianyi/platforms/MLU_590/bernini_r_s2v/run.sh \
  --image /workspace/tianyi/models/bernini_r_s2v/portrait.jpg \
  --mask /workspace/tianyi/models/bernini_r_s2v/portrait-speaker-mask.png \
  --audio /workspace/tianyi/models/bernini_r_s2v/sample-speech.wav --seed 42 \
  --output /outputs/bernini.mp4
```

## Evaluation

```bash
python3 evaluation/bernini_s2v_vbench/evaluate_MLU590.py --model bernini_r_s2v
```

The evaluator downloads the author's portrait and speech, builds the mask
and scores one clip. It writes `bernini.mp4` and `vbench_metrics.json` to
`outputs/bernini_r_s2v/vbench-mlu590/`. The nine VBench dimensions measure
video quality. The demo has no reference for lip synchronization.
