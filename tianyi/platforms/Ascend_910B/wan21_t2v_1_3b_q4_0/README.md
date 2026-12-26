# Wan2.1 T2V 1.3B Q4_0 on Ascend 910B

The runner downloads the [checkpoint](https://huggingface.co/calcuis/wan-1.3b-gguf/tree/0652f175f44055eb60cca26dd7cd89c14abe22ce) from Hugging Face and generates 25 frames at 480 × 480 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan21_t2v_1_3b_q4_0/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/example.mp4
```

Score the 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions on CPU.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model wan21_t2v_1_3b_q4_0
```
