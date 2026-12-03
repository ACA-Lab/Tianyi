# Tune-A-Video DF Bear Guitar

Generate 3 frames at 512 × 512 and 8 FPS on one A100. The trained temporal UNet runs in FP16, using the checkpoint’s PNDM scheduler, 50 steps, guidance 7.5 and a CUDA generator. The archived loader maps the checkpoint’s Inflated3D block names to the corresponding Tune-A-Video classes. [Published weights](https://huggingface.co/Tune-A-Video-library/df-cpt-mo-di-bear-guitar/tree/0cccc313f58e3e3086b386871f0be3e0476d0e7a) · [Sampling settings](config.json)

```bash
bash tianyi/models/tuneavideo_df_bear_guitar/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/tuneavideo_df_bear_guitar/swimmer.mp4
```

All 15 clips decoded in the archived run. The mean across 16 VBench dimensions was **0.693214**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model tuneavideo_df_bear_guitar
```
