# Wan2.1 VACE 14B Q6_K on Ascend 910B

The runner downloads the [VACE checkpoint](https://huggingface.co/QuantStack/Wan2.1_14B_VACE-GGUF) and [CausVid LoRA](https://huggingface.co/Kijai/WanVideo_comfy) from Hugging Face. Four UniPC steps produce 81 frames at 1280 × 720 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan21_vace_q6_k/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/example.mp4
```

Score the 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions on CPU.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model wan21_vace_q6_k
```
