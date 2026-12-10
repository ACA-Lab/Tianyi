# LingBot World V2 14B Causal Fast

The launcher downloads the pinned checkpoint from Hugging Face and runs the BF16 model on five A100s. It uses the first 61 frames of the author's Example 03 camera path and generates at 16 fps. The archived square benchmark inputs produced 624 × 624 videos. [Author implementation](https://github.com/Robbyant/lingbot-world-v2)

Example input · [source.jpg](source.jpg)

```bash
bash tianyi/models/lingbot_world_v2_causal_fast/run.sh --image /workspace/tianyi/models/lingbot_world_v2_causal_fast/source.jpg --prompt "A brown bear in the water with a fish in its mouth." --output /outputs/lingbot-v2.mp4
python3 -m evaluation.vbench_i2v.evaluate --model lingbot_world_v2_causal_fast
```

The archived 15-pair VBench I2V **nine-dimension proxy** score was **0.87080901345346**. Camera motion is excluded because Example 03 turns opposite to the frozen left-pan labels. The evaluation enables model offload for the first sample and reloads the model before the second and third samples, matching the archived runs. [VBench I2V protocol](../../../evaluation/vbench_i2v/README.md)
