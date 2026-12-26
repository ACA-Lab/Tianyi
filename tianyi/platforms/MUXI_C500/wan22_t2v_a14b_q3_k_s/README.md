# Wan2.2 T2V A14B Q3_K_S on MetaX C500

This text-to-video model uses two Q3_K_S experts for the high- and low-noise
stages. The shared A100 workflow runs 20 UniPC steps per expert with the simple
schedule, shift 5 and guidance 5. The latent is configured at 832 × 480. The
runner preserves the 416 × 240 output from the VAE and saves all 81 frames at
16 fps. [Quantized checkpoints](https://huggingface.co/bullerwins/Wan2.2-T2V-A14B-GGUF/tree/f021e94acfde37bc70bf7b27295b0fa5c1f8e270) · [Workflow](../../../models/wan22_t2v_a14b_q3_k_s/workflow.json)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node. The launcher downloads the experts, text encoder, and VAE on first use.

```sh
bash tianyi/platforms/MUXI_C500/wan22_t2v_a14b_q3_k_s/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan22-q3ks.mp4
```

The VBench evaluation uses 15 fixed prompts with seeds 42–56. The C500
acceptance score across the 16 dimensions was **0.677488**.
[VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan22_t2v_a14b_q3_k_s
```
