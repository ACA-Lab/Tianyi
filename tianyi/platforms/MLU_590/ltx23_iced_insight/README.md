# LTX-2.3 ICEdit Insight on MLU590

[ICEdit Insight](https://github.com/joyfoxai/LTX2-ICEdit-Insight/tree/e54392f735fa7f3e8640fb6fe70bc08c5f5dcf5d) restores fine detail in compressed video. The restoration LoRA runs at strength 1.0 with the author's five-step schedule. The FP8 checkpoint uses BF16 computation on the MLU.

## Inference

Put the input clip in `outputs/road.mp4`. From the repository root, run the following command with the [shared MLU590 image](../../../../dockerfiles/Dockerfile_MLU590).

```bash
bash tianyi/platforms/MLU_590/ltx23_iced_insight/run.sh --video /outputs/road.mp4 \
    --prompt "Remove compression artifacts and restore fine detail." \
    --seed 42 --output /outputs/restored.mp4
```

The first run downloads the [checkpoint and LoRA](https://huggingface.co/joyfox/LTX2.3-ICEdit-Insight), the LTX upscaler and [Gemma](https://modelscope.cn/models/google/gemma-3-12b-it). The output contains 17 frames at 320 × 512 and 24 fps.

## VBench I2V

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx23_iced_insight
```

For each of the 15 [VBench inputs](../../../../evaluation/vbench_i2v/README.md), the runner repeats the image for 17 frames and encodes a lossless H.264 clip. The ten-dimension mean was 0.715194 on MLU590 and 0.713649 on A100.
