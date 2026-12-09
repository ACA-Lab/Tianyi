# daVinci-MagiHuman FP8 on MetaX C500

daVinci-MagiHuman generates video and audio together from a text prompt. This
runner downloads the distilled FP8 checkpoint and runs BF16 linear operations
with the checkpoint's scales, as on A100. The C500 uses the eager TurboVAE
path and writes four-second 448 × 256 videos with 101 frames at 25 fps. Sampling
uses eight steps and CFG 1. [FP8 weights](https://huggingface.co/SanDiegoDude/daVinci-MagiHuman-FP8) ·
[Author code](https://github.com/GAIR-NLP/daVinci-MagiHuman)

```sh
bash tianyi/platforms/MUXI_C500/davinci_magihuman_fp8/run.sh \
  --prompt 'Two people talk at a cafe table.' --seed 42 --output /outputs/cafe.mp4
```

The [VBench evaluation](../../../../evaluation/vbench_t2v/) uses the same 15
prompts and seeds as A100 and averages 16 video metrics. The accepted C500
score was 0.3977, compared with 0.3907 on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model davinci_magihuman_fp8
```
