# Yume-I2V-540P

The A100 run used six GPUs with FSDP FULL_SHARD, BF16 weights and CPU T5. The author sampler used 50 steps and exported 32 frames at 960 × 544 and 16 fps. Set `GPU_ID` to six GPU IDs if the default devices 0–5 are unavailable. [Author code](https://github.com/stdstu12/YUME/tree/111c3fab7fb020d1e261a68be6ec78a3fecc8d5b) · [Frozen checkpoint](https://huggingface.co/stdstu123/Yume-I2V-540P/tree/4eb626b3f5c92e65f8b173c571b760a9ca7b1020) · [Launch settings](config.json)

Example input · [input.jpg](input.jpg)

```bash
bash tianyi/models/yume_i2v_540p/run.sh --image /workspace/tianyi/models/yume_i2v_540p/input.jpg --prompt "A brown bear in the water with a fish in its mouth."
python3 evaluation/vbench_i2v/evaluate.py --model yume_i2v_540p
```

The archived 15-video VBench-I2V score is **0.8069820907417922**.
