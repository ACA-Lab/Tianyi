# Bernini-R GGUF Q4_K_M on MetaX C500

Bernini-R generates video from text using separate high- and low-noise
Q4_K_M experts. The shared A100 workflow uses FP16 denoising, a scaled FP8
UMT5 encoder with FP16 computation, and BF16 VAE decoding. The native
guider follows a 30-step Euler schedule and writes 33 frames at
832 × 480 and 16 fps.
[Model weights](https://huggingface.co/vantagewithai/Bernini-R-GGUF-ComfyUI/tree/d0659e3bfd1de4ac8c7935c59c7744eb010bca3f) ·
[Native guider](https://github.com/neuregex/ComfyUI-BerniniR/tree/1bd2745ad0a5bc0f1e3e17fe12f6dfcdb1a8366a)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card's render node. The
launcher downloads the weights on first use.

```sh
tianyi/platforms/MUXI_C500/bernini_r_gguf_q4_k_m/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/bernini_q4.mp4
```

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) evaluates the
same 15 prompts and seeds 42–56 as on A100. The CPU scorer checks all 33
frames per clip. The 16-dimension mean was 0.71085 on C500 and 0.71098 on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model bernini_r_gguf_q4_k_m
```
