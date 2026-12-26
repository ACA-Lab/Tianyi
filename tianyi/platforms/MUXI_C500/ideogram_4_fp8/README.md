# Ideogram 4 FP8 on MetaX C500

[Ideogram 4 FP8](https://huggingface.co/ideogram-ai/ideogram-4-fp8) generates images from text using separate conditional and unconditional transformers. On C500, attention processes 256 queries at a time and accumulates over all keys in FP32 before returning FP16 values. The runner uses FP8 weights with FP16 computation and the [A100 sampling settings](../../../models/ideogram_4_fp8/config.json).

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned render node. Accept the model terms on Hugging Face and set `HF_TOKEN` for the first download.

This command draws the initial noise on the CPU and generates a 512 × 512 image in 50 FlowMatch Euler steps with guidance 7.5.

```sh
bash tianyi/platforms/MUXI_C500/ideogram_4_fp8/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts with seeds 42–141. The CPU scorer reports the mean of the single-object and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ideogram_4_fp8
```
