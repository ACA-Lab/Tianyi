# Causal Forcing on MetaX C500

[Causal Forcing](https://github.com/thu-ml/Causal-Forcing) generates a video in blocks of three latent frames. It runs four BF16 denoising steps per block using the [A100 sampling configuration](../../../models/causal_forcing/config.json). C500 uses PyTorch scaled dot product attention for the cached keys and values and for text cross-attention.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The runner downloads the [chunkwise checkpoint](https://huggingface.co/zhuhz22/Causal-Forcing) and [Wan 2.1 1.3B components](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) on first use. It decodes 21 latent frames into 81 frames at 832 × 480 and 16 fps.

```sh
bash tianyi/platforms/MUXI_C500/causal_forcing/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) generates one video per prompt with seeds 42–56. The CPU evaluator checks all 15 clips and averages the 16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model causal_forcing
```
