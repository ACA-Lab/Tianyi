# Wan2.2 T2V A14B Q4_K_M on MetaX C500

This workflow generates video from text using the two
[Wan2.2 Q4_K_M experts](https://huggingface.co/QuantStack/Wan2.2-T2V-A14B-GGUF/tree/73eafba53a1a8f29254e4c77f92e74ea27d7cd6f).
The shared C500 image includes ComfyUI and its GGUF loader. The launcher
downloads the two experts, FP16 UMT5 encoder and Wan2.1 VAE from Hugging Face.

The workflow uses 20 Euler steps on the simple schedule, switches experts
after step 10 and uses CFG 3.5. ComfyUI writes 57 frames at 1280 × 704 and
16 fps.

```sh
bash tianyi/platforms/MUXI_C500/wan22_t2v_a14b_q4_k_m/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan22-q4.mp4
```

Run the [VBench T2V evaluation](../../../../evaluation/vbench_t2v/README.md)
with the same shared image.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan22_t2v_a14b_q4_k_m
```
