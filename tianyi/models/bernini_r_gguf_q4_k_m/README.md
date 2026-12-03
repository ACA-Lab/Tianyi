# Bernini-R GGUF Q4_K_M

The native Bernini-R guider switches between the high- and low-noise Q4_K_M experts. Generation uses the scaled FP8 UMT5 encoder, an FP32 Wan VAE and 30 Euler steps. The author’s video node writes 33 frames at 832 × 480 and 16 fps to H.264. [Checkpoints](https://huggingface.co/vantagewithai/Bernini-R-GGUF-ComfyUI/tree/d0659e3bfd1de4ac8c7935c59c7744eb010bca3f) · [Sampler and video writer](https://github.com/neuregex/ComfyUI-BerniniR/tree/1bd2745ad0a5bc0f1e3e17fe12f6dfcdb1a8366a)

```sh
bash tianyi/models/bernini_r_gguf_q4_k_m/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/bernini_r_gguf_q4_k_m/sample.mp4
python3 evaluation/vbench_t2v/evaluate.py --model bernini_r_gguf_q4_k_m
```

Run `M002140-bernini-r-q4-t2v-20261124` generated one video for each of 15 prompts on one A100. The mean over the 16 VBench dimensions was **0.711009** at six decimal places. [Evaluation](../../../evaluation/vbench_t2v/README.md)
