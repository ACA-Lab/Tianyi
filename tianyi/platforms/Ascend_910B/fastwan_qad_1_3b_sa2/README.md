# FastWan QAD 1.3B SA2 on Ascend 910B

The runner downloads the [QAD transformer](https://huggingface.co/FastVideo/FastWan-QAD-1.3B-SA2) and [Wan2.1 base](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) from Hugging Face. It uses dense BF16 attention and three UniPC steps.

```bash
bash tianyi/platforms/Ascend_910B/fastwan_qad_1_3b_sa2/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

The [VBench proxy](../../../../evaluation/vbench_t2v/) scores 15 prompts at 17 frames per clip, 832 × 480 and 24 fps.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model fastwan_qad_1_3b_sa2
```
