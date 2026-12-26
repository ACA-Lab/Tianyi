# SkyReels V3 A2V on MLU590

SkyReels V3 A2V animates a still portrait from a speech recording and a text prompt. This entry uses the author's 19B talking-avatar checkpoint, the four-step sampler and FP8 weight offload. It downloads the pinned checkpoint from Hugging Face.

## Inference

```bash
bash tianyi/platforms/MLU_590/skyreels_v3_a2v/run.sh --image /outputs/portrait.png --audio /outputs/speech.wav --prompt "A man is giving a speech." --seed 42 --output /outputs/skyreels.mp4
```

Put the input files in the host output directory mounted by the MLU launcher as `/outputs`.

## Evaluation

```bash
python3 evaluation/skyreels_v3_syncnet/evaluate_MLU590.py --model skyreels_v3_a2v
```

The evaluator prepares 15 fixed LibriSpeech clips and reports the mean SyncNet distance on the generated videos.
