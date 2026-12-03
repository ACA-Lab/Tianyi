# Wan2.1 T2V 1.3B Q4_0

The original single-A100 ComfyUI graph samples 25 frames at 480 × 480 and 16 fps with 30 UniPC steps, CFG 6 and shift 8. Both the Q4_0 transformer and Q4_K_M UMT5 text encoder come from this release. The native SaveVideo node writes the MP4. [Checkpoint](https://huggingface.co/calcuis/wan-1.3b-gguf/tree/0652f175f44055eb60cca26dd7cd89c14abe22ce) · [Scored ComfyUI graph](workflow.json)

```sh
bash tianyi/models/wan21_t2v_1_3b_q4_0/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/example.mp4
```

The 15 frozen fixtures scored **0.6344586812787216** on `vbench_macro_mean_16`. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan21_t2v_1_3b_q4_0
```
