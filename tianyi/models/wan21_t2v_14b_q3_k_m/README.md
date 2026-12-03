# Wan2.1 T2V 14B Q3_K_M

The original single-A100 ComfyUI graph samples 49 frames at 832 × 480 and 16 fps with 30 UniPC steps, CFG 5 and shift 5. Its WanImageToVideo node receives an empty starting latent and text conditioning. The native SaveVideo node writes the MP4. [Checkpoint](https://huggingface.co/city96/Wan2.1-T2V-14B-gguf/tree/511cbce9f475a6ca0269be901d23b125f44f5c0d) · [Scored ComfyUI graph](workflow.json)

```sh
bash tianyi/models/wan21_t2v_14b_q3_k_m/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/example.mp4
```

The 15 frozen fixtures scored **0.7098294316611956** on `vbench_macro_mean_16`. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan21_t2v_14b_q3_k_m
```
