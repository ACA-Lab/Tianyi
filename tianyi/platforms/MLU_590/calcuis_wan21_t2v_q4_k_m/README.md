# Calcuis Wan2.1 T2V 14B Q4_K_M on MLU590

[Calcuis Wan](https://huggingface.co/calcuis/wan-gguf) generates 81 frames at
832 × 480 and 16 fps from a text prompt. The first run downloads the Q4_K_M
transformer, UMT5 encoder and Wan VAE listed in the
[shared configuration](../../../models/calcuis_wan21_t2v_q4_k_m/config.json).

## Inference

The [workflow](../../../models/calcuis_wan21_t2v_q4_k_m/workflow.json) uses
UniPC with the simple schedule, 50 steps, CFG 5 and shift 5. The MLU processes
128 query rows at a time, each attending to all frames.

```bash
bash tianyi/platforms/MLU_590/calcuis_wan21_t2v_q4_k_m/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model calcuis_wan21_t2v_q4_k_m
```

The [VBench diagnostic](../../../../evaluation/vbench_t2v) scores one clip per
prompt for 15 prompts, with seeds 42–56. The reported mean covers 16 dimensions
on the original 81-frame clips. The 125-frame benchmark was not run.
