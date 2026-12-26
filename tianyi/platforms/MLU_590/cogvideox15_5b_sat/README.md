# CogVideoX 1.5 5B SAT on MLU590

[CogVideoX 1.5](https://huggingface.co/zai-org/CogVideoX1.5-5B-SAT/tree/5b0363881e1546dcbf775739a5ef94790da383cd)
animates a still image from a text prompt. The SAT runner downloads the I2V
transformer, T5 encoder and VAE from the revision in the
[shared A100 configuration](../../../models/cogvideox15_5b_sat/config.json).

## Inference

The single-card BF16 sampler uses 50 steps, guidance scale 6 and guidance
exponent 5. Six latent frames decode to 20 frames at 768 × 768 and 16 fps.

Example input · [reference.jpg](../../../models/cogvideox15_5b_sat/reference.jpg)

```bash
bash tianyi/platforms/MLU_590/cogvideox15_5b_sat/run.sh \
  --image /workspace/tianyi/models/cogvideox15_5b_sat/reference.jpg --seed 42 \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --output /outputs/cogvideo.mp4
```

## Evaluation

```bash
python3 evaluation/cogvideox15_sat_vbench/evaluate_MLU590.py --model cogvideox15_5b_sat
```

The evaluator downloads [15 VBench-I2V examples](../../../../evaluation/vbench_i2v/fixtures.json)
and keeps the 20-frame outputs in `native_videos/`. The A100 comparison uses
only the first 16 frames of each video. The evaluator writes these clips to
`videos/` and reports the mean of ten dimensions in `vbench_metrics.json`.
All three outputs are under `outputs/cogvideox15_5b_sat/vbench-i2v15-mlu590/`.
