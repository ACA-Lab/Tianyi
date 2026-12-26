# Open-Sora v2 on MetaX C500

FLUX generates a 1024 × 576 image from the prompt. Open-Sora animates that image into a 129-frame video at 336 × 192 and 24 fps. Both stages use 50 steps in BF16. The [A100 launcher](../../../models/opensora_v2/infer.py) keeps T5 on the CPU and alternates the two models on one card.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your allocated render node. The first run downloads the [publisher's weights](https://huggingface.co/hpcai-tech/Open-Sora-v2/tree/5dd4b85059c49be387828d833060d80036cb160d).

```sh
bash tianyi/platforms/MUXI_C500/opensora_v2/run.sh \
  --prompt "Rain falling gently on the ocean" --seed 42 \
  --output /outputs/opensora-v2.mp4
```

## Evaluation

The [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) generates one video per prompt with seeds 42–56 and averages 16 dimension scores on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model opensora_v2
```
