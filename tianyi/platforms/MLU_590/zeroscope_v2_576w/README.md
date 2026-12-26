# Zeroscope v2 576w on MLU590

Zeroscope v2 576w generates short videos from a text prompt. Both platforms use the same FP16 checkpoint, DPM-Solver++ scheduler, 40 sampling steps and guidance 7.5. Each clip has 24 frames at 576 × 320 and is encoded at 8 fps. MLU590 approximates the A100 initial noise from the same seed. [Checkpoint](https://huggingface.co/cerspense/zeroscope_v2_576w/tree/6963642a64dbefa93663d1ecebb4ceda2d9ecb28)

## Inference

```sh
bash tianyi/platforms/MLU_590/zeroscope_v2_576w/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/zeroscope_v2_576w/sample.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model zeroscope_v2_576w
```

The archived 15-prompt VBench run scored 0.640037 on MLU590 and 0.636595 on A100 across 16 dimensions.
