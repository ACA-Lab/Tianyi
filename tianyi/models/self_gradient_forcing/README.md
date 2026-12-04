# Self Gradient Forcing

The A100 run used the framewise EMA checkpoint with the author's long-video sampler and a 21-frame KV cache. Each prompt produced 3,849 frames at 832 × 480 and 16 fps. [Checkpoint](https://huggingface.co/JunhaoZhuang/Self_Gradient_Forcing/tree/4c01df53cddfb45da0a5d12885d90de1d7b570ba) · [Sampling settings](config.json)

```bash
bash tianyi/models/self_gradient_forcing/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/self-gradient-forcing.mp4
python3 evaluation/vbench_t2v/evaluate.py --model self_gradient_forcing
```

The archived 15-video VBench score is **0.703003**, the mean of 16 dimensions.
