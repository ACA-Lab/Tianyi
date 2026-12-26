# Text2Video-Zero Anime on MLU590

[PAIR's anime DreamBooth checkpoint](https://huggingface.co/PAIR/text2video-zero-controlnet-canny-anime/tree/a899ef66873284213cc9f5f2eac3602166490b2e) animates a text prompt without a Canny image. The launcher downloads the same weights and reads the same [sampling settings](../../../models/text2video_zero_anime/config.json) as the A100 runner.

## Setup

If the math tables are missing, build them once with PyTorch 2.6.0+cu124 on A100. Share `$HF_HOME/tianyi` with the MLU host.

```sh
python3 -m scripts.build_mlu590_sincos
python3 tianyi/platforms/MLU_590/ernie_image_q4_k_m/tables.py
python3 -m tianyi.platforms.MLU_590.text2video_zero_anime.tables
```

## Inference

The FP16 pipeline uses PNDM with 50 steps, guidance 7.5 and motion strength 12 on both axes. The CPU reproduces the noise, CLIP and U-Net reductions. The MLU runs the motion warp and VAE decoder. Allow extra time for CPU computation.

```sh
bash tianyi/platforms/MLU_590/text2video_zero_anime/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/text2video_zero_anime/sample.mp4
```

## VBench

The [evaluation](../../../../evaluation/vbench_t2v/README.md) generates 15 clips and reports the mean across 16 dimensions. Each clip contains four 256 × 256 frames at 4 fps.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model text2video_zero_anime
```
