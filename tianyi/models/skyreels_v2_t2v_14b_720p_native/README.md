# SkyReels V2 T2V 14B 720P Native

Generate video from a text prompt with the publisher's native pipeline and USP sequence parallelism on 2 A100s. The archived clips contain 121 frames at 1280 × 720 and 24 fps. [Checkpoint](https://huggingface.co/Skywork/SkyReels-V2-T2V-14B-720P/tree/57bc84a2172b60f4307d8560b10b7f811f8bcaff) · [Sampling arguments](config.json)

```bash
bash tianyi/models/skyreels_v2_t2v_14b_720p_native/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/skyreels_v2_t2v_14b_720p_native/sample.mp4
```

All 15 frozen clips decoded. Their VBench T2V mean across 16 dimensions was **0.686885**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model skyreels_v2_t2v_14b_720p_native
```
