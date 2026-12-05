# LightX2V Wan2.1 VAE (M001123)

Reconstructs the first 17 frames of a video in FP32 with PyTorch SDPA.

```bash
bash tianyi/platforms/MLU_590/lightx2v_wan21_vae/run.sh --video /outputs/clip.mp4 --output /outputs/reconstruction.npz
python3 evaluation/pexels_reconstruction/evaluate_MLU590.py --model lightx2v_wan21_vae
```

The archived MLU run averaged **29.404408075770867 dB PSNR** across ten Pexels clips.
