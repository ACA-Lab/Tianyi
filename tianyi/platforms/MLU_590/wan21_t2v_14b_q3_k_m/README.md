# Wan2.1 T2V 14B Q3_K_M on MLU590

This is the Q3_K_M GGUF release of the Wan2.1 14B text-to-video model. ComfyUI loads the transformer, FP16 UMT5 and Wan VAE from Hugging Face. On MLU590, self-attention processes up to 1024 queries at a time with the full key and value sequence. The workflow uses 30 UniPC steps, CFG 5 and shift 5. [Inference settings](../../../models/wan21_t2v_14b_q3_k_m/config.json) · [Workflow](../../../models/wan21_t2v_14b_q3_k_m/workflow.json)

## Inference

Run from the repository root. ComfyUI writes an 832 × 480 MP4 with 49 frames at 16 fps.

```sh
bash tianyi/platforms/MLU_590/wan21_t2v_14b_q3_k_m/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/wan21_t2v_14b_q3_k_m/sample.mp4
```

## Evaluation

The evaluator uses the 15 fixed VBench prompts. It scores three CLIP dimensions on MLU and the other 13 on CPU in the shared image. The archived mean was **0.706281**. [VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan21_t2v_14b_q3_k_m
```
