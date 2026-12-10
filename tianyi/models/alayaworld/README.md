# AlayaWorld

The A100 run used four GPUs, BF16, and the author's fixed case 1 camera path. Each clip has 32 frames at 448 × 256 and 24 fps. The sampler uses four steps with CFG 1. The launcher downloads the pinned checkpoints. Set `HF_TOKEN` to a token from an account with Gemma access. [Author code](https://github.com/AlayaLab/AlayaWorld) · [Gemma access](https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized)

Example input · [input.jpg](input.jpg)

```bash
bash tianyi/models/alayaworld/run.sh --image /workspace/tianyi/models/alayaworld/input.jpg --prompt "A brown bear in the water with a fish in its mouth."
python3 evaluation/vbench_i2v/evaluate.py --model alayaworld
```

The archived 15-video VBench I2V score is **0.771482**.
