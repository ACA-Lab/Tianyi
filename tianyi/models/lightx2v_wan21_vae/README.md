# LightX2V Wan2.1 VAE

Reconstructs RGB video frames with the Wan2.1 VAE from [LightX2V Autoencoders](https://huggingface.co/lightx2v/Autoencoders). The A100 run used FP32 encoding and decoding.

Example input · [road-motion.mp4](road-motion.mp4)

```bash
bash tianyi/models/lightx2v_wan21_vae/run.sh --video /workspace/tianyi/models/lightx2v_wan21_vae/road-motion.mp4 --output /outputs/reconstruction.npz
```

The output contains 17 RGB frames as a uint8 array. See the [Pexels evaluation](../../../evaluation/pexels_reconstruction/) for the ten-clip reconstruction score.
