# Wan2.2 TI2V 5B on MetaX C500

Wan2.2 TI2V generates video from text or an image. This runner uses the [A100 text-to-video configuration](../../../models/wan22_ti2v_5b/config.json) with 50 UniPC steps, guidance 5 and model CPU offload. The pipeline uses BF16 with a separate FP32 VAE. On C500 the first UMT5 attention block computes its Q, K and V projections in chunks, rounding each partial sum to BF16.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the [Wan checkpoint](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers). Each clip contains 121 frames at 1280 × 704 and 24 fps.

```sh
bash tianyi/platforms/MUXI_C500/wan22_ti2v_5b/run.sh \
  --prompt "A person swimming in the ocean" --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) generates 15 clips with CPU seeds 42–56. The evaluator runs on CPU and averages the 16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan22_ti2v_5b
```
