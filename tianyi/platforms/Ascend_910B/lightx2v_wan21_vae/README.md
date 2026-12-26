# LightX2V Wan2.1 VAE on Ascend 910B

[LightX2V](https://huggingface.co/lightx2v/Autoencoders) reconstructs 17 frames per clip in FP32. The Pexels benchmark downloads ten clips and measures PSNR on the rounded RGB frames.

```bash
bash tianyi/platforms/Ascend_910B/lightx2v_wan21_vae/run.sh --video /workspace/tianyi/models/lightx2v_wan21_vae/road-motion.mp4 --output /outputs/reconstruction.npz
python3 evaluation/pexels_reconstruction/evaluate_ascend910b.py --model lightx2v_wan21_vae
```
