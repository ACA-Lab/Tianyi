# Obscura Remova author demo

The author's first video demo shows the occluded guide on top and the author's generated restoration below. Preparation extracts all 97 upper-panel frames at 1280 × 736 for inference. The scorer compares the resulting seed-42 video with the 97 corresponding lower-panel frames. [Author demo](https://huggingface.co/WepeNerd/Obscura_Remova/blob/907f5d25e0b1d8fcc15936a064fd85b4609e7d2b/examples/1.mp4)

```bash
python3 evaluation/obscura_remova_demo/evaluate.py download --work-dir outputs/obscura_remova
scripts/run_a100.sh a100-cu124-py310-cpu python -m evaluation.obscura_remova_demo.evaluate prepare --work-dir /outputs/obscura_remova
GPU_ID=0 tianyi/models/obscura_remova/run.sh \
  --guide-dir /outputs/obscura_remova/guide --seed 42 \
  --prompt 'Remove the window curtains from the foreground.' \
  --output /outputs/obscura_remova/generated.mp4
scripts/run_a100.sh a100-cu124-py310-cpu python -m evaluation.obscura_remova_demo.evaluate score --work-dir /outputs/obscura_remova
```

The archived global RGB PSNR was **27.23 dB**. It measures reproduction similarity to the displayed author output, including its overlays and encoding differences. The demo provides no ground-truth video.

## MetaX C500

~~~sh
python3 -m evaluation.obscura_remova_demo.evaluate_MUXIC500
~~~

The launcher downloads the same author demo and scores the same 97 frames. The C500 result was **27.37770 dB** global RGB PSNR. Use `--score-only` to evaluate an existing `generated.mp4` in `--output-dir`. [C500 inference](../../tianyi/platforms/MUXI_C500/obscura_remova/README.md)
