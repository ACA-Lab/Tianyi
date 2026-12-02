# Wan2.2 TI2V 5B Q6_K

Generate 121 frames at 1280 × 704 and 16 fps from text. The archived graph uses 50 Euler steps with the simple scheduler, CFG 5, shift 5 and tiled VAE decoding. [GGUF weights](https://huggingface.co/QuantStack/Wan2.2-TI2V-5B-GGUF/tree/57437632ddd08bdcbd1508c866aa22e126ed51d2) · [Workflow](workflow.json)

```bash
bash tianyi/models/wan22_ti2v_5b_q6_k/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan22_ti2v_5b_q6_k/sample.mp4
```

Run `M001655-b1-vbench15-20261113` split the 15 prompts across two independent A100 workers. All 15 videos decoded and the VBench macro mean across 16 dimensions was **0.6739927752910322**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model wan22_ti2v_5b_q6_k
```
