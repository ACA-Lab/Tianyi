# Sulphur 2 Q4_K_M (aman5g) on MetaX C500

Sulphur 2 generates video with synchronized audio using the quantized LTX-2.3 transformer. It uses eight Euler ancestral CFG++ steps, a 2× latent upscaler and three LCM refinement steps. As on A100, the request seed controls the first stage and the refinement seed stays at 42. [Publisher weights](https://huggingface.co/aman5g/Sulphur-2-base-GGUF/tree/f218b279a41635f03149a8af024a3cfaabb02d0a)

Set `MUXI_RENDER_DEVICE` and use the shared C500 image. The launcher downloads the published weights and writes a 1344 × 768 MP4 with 241 frames at 24 fps.

```sh
bash tianyi/platforms/MUXI_C500/sulphur_2_q4_k_m/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/sulphur-2.mp4
```

Evaluation uses the same 15 frozen VBench prompts and seeds 42–56 as A100. The GPU scorer reports a mean across 16 dimensions. C500 scored 0.582909 and A100 scored 0.569649. [Dataset and evaluation](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model sulphur_2_q4_k_m
```
