# LTX-Video 0.9.7 Dev on MLU590

LTX-Video generates a 121-frame clip from a prompt. It takes 30 steps
at 448 × 320, doubles the latent resolution and refines the result for
10 steps at 896 × 640. The output is a 704 × 512 MP4 at 24 fps.

## Inference

Run from the repository root. The first run downloads the
[video model](https://huggingface.co/Lightricks/LTX-Video-0.9.7-dev/tree/2101082f5eb5540770a2df43747feadb6f69b889)
and [spatial upscaler](https://huggingface.co/Lightricks/ltxv-spatial-upscaler-0.9.7/tree/c96c168c2bd8bbc82c9fe8259e5f89f8b2ea293f).

```bash
bash tianyi/platforms/MLU_590/ltx_video_097_dev/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 \
    --output /outputs/ltx_video_097_dev/swimmer.mp4
```

Both platforms use the [same settings](../../../models/ltx_video_097_dev/config.json)
and reset the CPU generator to the same seed for each pass. The MLU
runs T5, denoising, upsampling and decoding. The CPU builds the rotary
position tables.

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx_video_097_dev
```

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) scores all 15 clips
on CPU. The mean across 16 dimensions was **0.563446** on MLU590 and
**0.561228** on A100.
