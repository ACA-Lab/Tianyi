# NAVA

[NAVA](https://github.com/ernie-research/NAVA) generates synchronized audio and video from a prompt. The [FP8 checkpoint](https://huggingface.co/baidu/NAVA) and its encoders download automatically. The recorded route uses one A100, BF16 compute and 50 denoising steps, and produces 145 frames at 1280 × 704 and 24 fps.

```bash
bash tianyi/models/nava/run.sh \
    --prompt "Waves break on a rocky shore" --seed 42 --output outputs/shore.mp4
```

The archived VBench run scored **0.608529** across 16 visual dimensions on 15 prompts. The MP4s also contain the generated audio.

```bash
python3 evaluation/vbench_t2v/evaluate.py --model nava
```
