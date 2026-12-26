# Calcuis Wan2.1 T2V 14B Q4_K_M on Ascend 910B

The runner downloads the [checkpoint](https://huggingface.co/calcuis/wan-gguf/tree/a06b67e9de7a93117b8734c24bcae740dfd2cdad) from Hugging Face and generates 81 frames at 832 × 480 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/calcuis_wan21_t2v_q4_k_m/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/calcuis_wan/video.mp4
```

The [VBench evaluation](../../../../evaluation/vbench_t2v/) uses the same 15 prompts and 81 decoded frames as the A100 diagnostic run. The full benchmark requires 125 frames.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model calcuis_wan21_t2v_q4_k_m
```
