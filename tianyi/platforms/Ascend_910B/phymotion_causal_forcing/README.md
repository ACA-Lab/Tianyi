# PhyMotion Causal Forcing on Ascend 910B

The runner downloads the [PhyMotion adapter](https://huggingface.co/6kplus/PhyMotion-CausalForcing-1.3B), [Causal Forcing checkpoint](https://huggingface.co/zhuhz22/Causal-Forcing) and [Wan 2.1](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) weights. Each clip has 45 frames at 832 × 480.

```bash
bash tianyi/platforms/Ascend_910B/phymotion_causal_forcing/run.sh --prompt 'A ball bounces down a flight of stairs' --seed 42 --output /outputs/ball.mp4
```

Generate and score the 15 [VBench](../../../../evaluation/vbench_t2v/) clips.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model phymotion_causal_forcing
```
