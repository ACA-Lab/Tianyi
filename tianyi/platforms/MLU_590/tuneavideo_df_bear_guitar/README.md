# Tune-A-Video DF Bear Guitar on MLU590

This Tune-A-Video checkpoint uses an FP16 temporal UNet and the original PNDM scheduler. It generates three 512 × 512 frames at 8 fps with 50 steps and guidance 7.5 on one MLU590. The loader maps the checkpoint’s Inflated3D block names to the author’s UNet classes. Weights download from Hugging Face on the first run. [Checkpoint](https://huggingface.co/Tune-A-Video-library/df-cpt-mo-di-bear-guitar/tree/0cccc313f58e3e3086b386871f0be3e0476d0e7a) · [Sampling settings](../../../models/tuneavideo_df_bear_guitar/config.json)

```sh
bash tianyi/platforms/MLU_590/tuneavideo_df_bear_guitar/run.sh --prompt 'a brown bear plays guitar' --seed 42 --output /outputs/tuneavideo_df_bear_guitar/sample.mp4
```

VBench scores the 15 generated clips across 16 dimensions on CPU. The archived mean was **0.715932** on MLU590 and **0.693214** on A100. [Evaluation protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model tuneavideo_df_bear_guitar
```
