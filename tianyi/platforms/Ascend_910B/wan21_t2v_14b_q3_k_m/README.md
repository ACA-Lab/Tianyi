# Wan2.1 T2V 14B Q3_K_M on Ascend 910B

The runner downloads the [checkpoint](https://huggingface.co/city96/Wan2.1-T2V-14B-gguf/tree/511cbce9f475a6ca0269be901d23b125f44f5c0d) from Hugging Face and generates 49 frames at 832 × 480 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan21_t2v_14b_q3_k_m/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/example.mp4
```

Score the 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions on CPU.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model wan21_t2v_14b_q3_k_m
```
