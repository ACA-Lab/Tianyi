# Wan2.1 T2V 1.3B Q4_0 on MLU590

This release pairs a Q4_0 Wan2.1 text-to-video transformer with a Q4_K_M UMT5 text encoder. The shared image downloads both weights from Hugging Face and runs the A100 ComfyUI graph on MLU590. It samples with 30 UniPC steps, CFG 6 and shift 8. [Weights](https://huggingface.co/calcuis/wan-1.3b-gguf/tree/0652f175f44055eb60cca26dd7cd89c14abe22ce) · [Workflow](../../../models/wan21_t2v_1_3b_q4_0/workflow.json)

## Inference

Run from the repository root. ComfyUI writes a 480 × 480 MP4 with 25 frames at 16 fps.

```sh
bash tianyi/platforms/MLU_590/wan21_t2v_1_3b_q4_0/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/wan21_t2v_1_3b_q4_0/sample.mp4
```

## Evaluation

The evaluator uses 15 fixed VBench prompts. It scores three CLIP dimensions on MLU and the other 13 on CPU in the shared image. The archived mean was **0.634110**. [VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan21_t2v_1_3b_q4_0
```
