# ABot-World 0.5B LF on MLU590

ABot-World generates an action-conditioned video from a reference image and a text prompt. This entry rolls out two consecutive blocks with the forward action `W`. It uses the same four-step BF16 schedule and TAE streaming decoder as the A100 benchmark, producing 21 frames at 1280 × 704 and 12 fps. The model and its companion weights download from the pinned Hugging Face revision. [Model weights](https://huggingface.co/acvlab/ABot-World-0-5B-LF/tree/d26a3003701e70d38cd17e2af2faf63bd4ff7632)

## Inference

Place the reference image under `outputs/` in the repository root.

```sh
bash tianyi/platforms/MLU_590/abot_world_0_5b_lf/run.sh --image /outputs/reference.png --prompt 'A camera moves forward along a forest path' --seed 42 --output /outputs/abot.mp4
```

## Evaluation

The evaluator downloads the VBench I2V fixtures, generates 15 clips on MLU590, and scores the ten dimensions on the CPU.

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model abot_world_0_5b_lf
```
