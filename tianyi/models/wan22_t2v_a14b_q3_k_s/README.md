# Wan2.2 T2V A14B Q3_K_S

The scored ComfyUI workflow uses bullerwins' Q3_K_S high- and low-noise experts for 20 UniPC steps each, with the simple schedule, shift 5 and CFG 5. Its latent node specifies 832 × 480, and its VAE decodes 81 frames at 416 × 240. The runner preserves that decoded size and encodes the WebP frames at 16 fps with FFmpeg 4.4.2, x264 core 163, CRF 18 and the medium preset. [Quantized checkpoints](https://huggingface.co/bullerwins/Wan2.2-T2V-A14B-GGUF/tree/f021e94acfde37bc70bf7b27295b0fa5c1f8e270) · [Scored workflow](workflow.json)

```sh
bash tianyi/models/wan22_t2v_a14b_q3_k_s/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/sample.mp4
```

The 15 text fixtures scored **0.6780141576894106** on `vbench_macro_mean_16`. The archived batch distributed the prompts across three independent single-A100 workers. The complete evaluation can run sequentially on one A100. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan22_t2v_a14b_q3_k_s
```
