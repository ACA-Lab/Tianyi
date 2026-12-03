# SkyReels V2 DF 14B 540P Native

Generate video from a text prompt with the publisher's native pipeline and USP sequence parallelism on 4 A100s. The archived clips contain 97 frames at 960 × 544 and 24 fps. [Checkpoint](https://huggingface.co/Skywork/SkyReels-V2-DF-14B-540P/tree/46ed789be08760a3e68d96bc78ddfd8c70be4eee) · [Sampling arguments](config.json)

```bash
bash tianyi/models/skyreels_v2_df_14b_540p_native/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/skyreels_v2_df_14b_540p_native/sample.mp4
```

All 15 frozen clips decoded. Their VBench T2V mean across 16 dimensions was **0.571438**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model skyreels_v2_df_14b_540p_native
```
