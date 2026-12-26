# Tune-A-Video Redshift Man Skiing on MLU590

This Tune-A-Video checkpoint uses an FP16 temporal UNet to generate eight 512 × 512 frames at 8 fps. It runs 50 steps with the checkpoint’s PNDM scheduler and guidance 7.5 on a single MLU590. The Diffusers 0.18 runtime uses a compatibility patch for the author’s attention API. [Checkpoint](https://huggingface.co/Tune-A-Video-library/redshift-man-skiing/tree/9cf1a15e2b2edd8f0113fbc957f4c4808a9c05c5) · [Sampling settings](../../../models/tuneavideo_redshift_man_skiing/config.json)

```sh
bash tianyi/platforms/MLU_590/tuneavideo_redshift_man_skiing/run.sh --prompt 'a person skiing down a mountain' --seed 42 --output /outputs/tuneavideo_redshift_man_skiing/sample.mp4
```

VBench scores the 15 generated clips across 16 dimensions on CPU. The archived mean was **0.677204** on MLU590 and **0.710501** on A100. [Evaluation protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model tuneavideo_redshift_man_skiing
```
