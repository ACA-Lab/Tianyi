# Kandinsky 5.0 I2V Lite 5s

The A100 run used the author's sampler with SDPA, CPU offload and 100 denoising steps. It produced 121 frames at 24 fps per clip. Three independent processes generated five archived videos each. The evaluation runs these groups in sequence on one GPU. [Author code and license](https://github.com/ai-forever/Kandinsky-5/tree/3a74261b957df0446c1969c5cedf8bbb07969ac2) · [Weights and sampling settings](config.json)

Example input · [input.jpg](input.jpg)

```bash
bash tianyi/models/kandinsky_5_i2v_lite_5s/run.sh --image /workspace/tianyi/models/kandinsky_5_i2v_lite_5s/input.jpg \
    --prompt "A brown bear in the water with a fish in its mouth." --output /outputs/kandinsky.mp4
python3 evaluation/vbench_i2v/evaluate.py --model kandinsky_5_i2v_lite_5s
```

The archived VBench-I2V score is **0.808047**.
