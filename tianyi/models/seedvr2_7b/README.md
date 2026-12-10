# SeedVR2 7B video restoration

The standard and sharp 7B checkpoints restore RGB video at 4× resolution. Each five-frame window uses one diffusion step, CFG 1, the released text embeddings, and a BF16 DiT on a single A100. Pass an ordered directory of PNG frames and choose the checkpoint with `--variant`. [Model weights](https://huggingface.co/ByteDance-Seed/SeedVR2-7B/tree/eb0c4281d41ba3767d4f14370f0e37e9e9180c16) · [SeedVR2](https://github.com/ByteDance-Seed/SeedVR/tree/e4de8c24441a67e1b7df56abea10645059bb1185)

Example input · [road-frames](road-frames/)

```sh
bash tianyi/models/seedvr2_7b/run.sh --frames /workspace/tianyi/models/seedvr2_7b/road-frames --output-dir /outputs/restored --variant standard
python3 evaluation/reds_seedvr/evaluate.py
```

On the 100 frames of REDS validation sequence 027, the standard checkpoint scored **20.467766 dB** mean RGB PSNR and **0.557903** mean SSIM. The sharp checkpoint produced identical RGB outputs on all 100 frames in the recorded run. [Evaluation protocol](../../../evaluation/reds_seedvr/README.md)
