# LTXV 0.9.7 Distilled Q4_K_M on MetaX C500

This workflow animates a reference image from a text prompt on one C500.
The launcher downloads the [distilled GGUF](https://huggingface.co/wsbagnsv1/ltxv-13b-0.9.7-distilled-GGUF/tree/2c526d7097e73fb5a94a2537efdc5488aee2c16d),
[FP16 T5](https://huggingface.co/comfyanonymous/flux_text_encoders) and
[BF16 VAE](https://huggingface.co/wsbagnsv1/ltxv-13b-0.9.7-dev-GGUF).
It uses eight Euler ancestral steps at guidance 1.

## Inference

From the repository root and set `MUXI_RENDER_DEVICE` to the assigned render node.

Example input · [bear.jpg](../../../models/ltxv_097_distilled_q4_k_m/bear.jpg)

```bash
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/ltxv_097_distilled_q4_k_m/run.sh \
  --image /workspace/tianyi/models/ltxv_097_distilled_q4_k_m/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

The [VBench I2V evaluator](../../../../evaluation/vbench_i2v/README.md)
uses 15 official images and prompts with seeds 42 through 56. The model
uses 25 fps conditioning. Each output contains 97 frames at 768 × 512,
encoded by FFmpeg 4.4.2 as H.264 at 24 fps and CRF 18.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltxv_097_distilled_q4_k_m
```

With both sets of clips scored on CPU, the ten-dimension VBench I2V
mean was **0.812337** on C500 and **0.812286** on A100.
