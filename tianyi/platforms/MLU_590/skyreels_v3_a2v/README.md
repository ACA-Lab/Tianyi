# SkyReels V3 A2V on MLU590

SkyReels V3 A2V animates a still portrait from a speech recording and a text prompt. This entry uses the author's 19B talking-avatar checkpoint, the four-step sampler and FP8 weight offload. It downloads the pinned checkpoint from Hugging Face.

## Inference

Example inputs · [portrait.jpg](../../../models/skyreels_v3_a2v/portrait.jpg) · [sample-speech.wav](../../../models/skyreels_v3_a2v/sample-speech.wav)

```bash
bash tianyi/platforms/MLU_590/skyreels_v3_a2v/run.sh \
  --image /workspace/tianyi/models/skyreels_v3_a2v/portrait.jpg \
  --audio /workspace/tianyi/models/skyreels_v3_a2v/sample-speech.wav \
  --prompt 'A person is giving a speech.' \
  --seed 42 --output /outputs/skyreels.mp4
```

## Evaluation

```bash
python3 evaluation/skyreels_v3_syncnet/evaluate_MLU590.py --model skyreels_v3_a2v
```

The evaluator prepares 15 fixed LibriSpeech clips and reports the mean SyncNet distance on the generated videos.
