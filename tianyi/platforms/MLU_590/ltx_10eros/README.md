# LTX 2.3 10Eros on MLU590

[10Eros](https://huggingface.co/adrepale/LTX2.3-10Eros-LoRA/tree/848ca4a86cd8f8930b39f1a123d6d62f116c816a) is a delta adapter for LTX 2.3 Distilled 1.1. The [image-to-video workflow](../../../models/ltx_10eros/workflow.json) uses strength 1, guidance 1 and eight Euler ancestral CFG++ steps. Each clip has audio and 121 frames at 512 × 768 and 24 fps.

## Inference

Build the [shared A100 tables](../chronoedit_14b/README.md#inference) once. The launcher downloads the [three checkpoints](../../../models/ltx_10eros/config.json) from Hugging Face. Gemma encodes the prompt on CPU. The MLU runs the BF16 denoiser and both decoders.

Example input · [bear.jpg](../../../models/ltx_10eros/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/ltx_10eros/run.sh \
  --image /workspace/tianyi/models/ltx_10eros/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltx_10eros/bear.mp4
```

## Evaluation

The [VBench I2V](../../../../evaluation/vbench_i2v/README.md) run generates 15 clips with seeds 42–56 and scores them on CPU. The ten-dimension mean was **0.789687** on MLU590 and **0.791082** on A100.

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx_10eros
```
