# Causal Forcing on MLU590

[Causal Forcing](https://github.com/thu-ml/Causal-Forcing/tree/8202903297918bcd12810fc4230a4db7fe065e64) generates a video from a prompt in seven blocks. Each block uses the earlier frames as context and takes four denoising steps. The [shared runner](../../../models/causal_forcing/infer.py) downloads the [chunkwise checkpoint](https://huggingface.co/zhuhz22/Causal-Forcing) and [Wan 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) components from Hugging Face.

## Inference

The model runs in BF16 on one MLU590 with Cambricon FlashAttention 2. The CPU handles the double-precision rotary embeddings, timestep features and flow conversion. The output has 81 frames at 832 × 480 and 16 fps.

```sh
bash tianyi/platforms/MLU_590/causal_forcing/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/swim.mp4
```

## Evaluation

Run the same 15 [VBench prompts](../../../../evaluation/vbench_t2v/fixtures.json) as A100 and average all 16 dimensions.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model causal_forcing
```

The VBench mean was 0.707765 on MLU590 and 0.740837 on A100.
