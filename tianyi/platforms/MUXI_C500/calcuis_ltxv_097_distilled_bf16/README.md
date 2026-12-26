# Calcuis LTX-Video 0.9.7 Distilled BF16 on MetaX C500

LTX-Video animates a reference image from a text prompt. This distilled
13B model uses eight LCM steps, CFG 1 and image strength 0.8. It produces
49 frames at 768 × 448 and 24 fps. The C500 launcher uses the A100
[workflow](../../../models/calcuis_ltxv_097_distilled_bf16/workflow.json)
and downloads the [BF16 GGUF](https://huggingface.co/calcuis/ltxv0.9.7-gguf),
[FP16 T5](https://huggingface.co/comfyanonymous/flux_text_encoders) and
[BF16 VAE](https://huggingface.co/ThePun1sher/ltxv-13b-0.9.7-dev-GGUF).

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) from the
repository root. Set `MUXI_RENDER_DEVICE` to the assigned render node.

Example input · [bear.jpg](../../../models/calcuis_ltxv_097_distilled_bf16/bear.jpg)

```bash
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/calcuis_ltxv_097_distilled_bf16/run.sh \
  --image /workspace/tianyi/models/calcuis_ltxv_097_distilled_bf16/bear.jpg \
  --prompt 'A bear in the water' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 image and
prompt pairs and scores ten video quality and alignment dimensions on CPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model calcuis_ltxv_097_distilled_bf16
```
