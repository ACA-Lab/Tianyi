# Bernini-R Q4_K_M on MLU590

[Bernini-R GGUF](https://huggingface.co/vantagewithai/Bernini-R-GGUF-ComfyUI) uses separate high- and low-noise experts to generate videos from text. The [A100 workflow](../../../models/bernini_r_gguf_q4_k_m/workflow.json) runs 30 Euler steps with the simple schedule. MLU590 uses FP16 for the experts and text encoder, BF16 for the VAE and two streams for weight transfers.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images). The first run downloads the two GGUF files, UMT5 encoder and Wan VAE from the [pinned Hugging Face revisions](../../../models/bernini_r_gguf_q4_k_m/config.json).

```bash
bash tianyi/platforms/MLU_590/bernini_r_gguf_q4_k_m/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

The output is an 832 × 480 MP4 with 33 frames at 16 fps.

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model bernini_r_gguf_q4_k_m
```

The evaluator generates one clip for each of the [15 VBench prompts](../../../../evaluation/vbench_t2v/fixtures.json) using seeds 42–56. It reports the mean across 16 dimensions.
