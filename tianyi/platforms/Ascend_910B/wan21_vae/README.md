# Wan 2.1 video VAE on Ascend 910B

The [Wan 2.1 VAE](https://huggingface.co/wangkanai/wan21-vae) reconstructs nine frames per clip in FP32. The DAVIS benchmark downloads the 2017 trainval set and measures PSNR on 15 clips before rounding or video encoding.

```bash
bash tianyi/platforms/Ascend_910B/wan21_vae/run.sh --input /workspace/tianyi/models/wan21_vae/road-motion.mp4 --output /outputs/reconstructed.mp4
python3 evaluation/davis_video_vae/evaluate_ascend910b.py --model wan21_vae
```
