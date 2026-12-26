# HuMo 1.7B on MLU590

[HuMo](https://github.com/Phantom-video/HuMo) animates a person from a reference image, a prompt and speech. One MLU590 generates 97 frames at 832 × 480 and 25 fps. The audio guides the motion. The output MP4 has no audio track.

## Inference

Use the [A100 settings](../../../models/humo_1_7b/config.json) and checkpoints from Hugging Face. Run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host. HuMo uses the tables to reproduce the initial noise for each seed.

Example input · [input.jpg](../../../models/humo_1_7b/input.jpg)

```bash
bash tianyi/platforms/MLU_590/humo_1_7b/run.sh \
  --image /workspace/tianyi/models/humo_1_7b/input.jpg \
  --prompt 'A person looks toward the camera.' \
  --seed 42 --output /outputs/generated.mp4
```

## VBench I2V

Omit `--audio` to use the author's `audio1.wav`. The benchmark uses that clip for all 15 prompts, seeds 42–56 and 50 UniPC steps. The CPU scorer averages ten VBench dimensions in the same image.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model humo_1_7b
```
