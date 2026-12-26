# LightX2V Wan2.1 VAE on MLU590

The [Wan2.1 VAE](https://huggingface.co/lightx2v/Autoencoders/tree/02cbfd1a0a336bbd87da49fd8cc155ed11ff123e) compresses a video into latents and decodes them back to RGB. Both stages run in FP32.

## Inference

Save a video with at least 17 frames as `outputs/clip.mp4`. The command resizes the first 17 frames to 256 × 256 and saves the decoded frames in the `reconstruction` array in `outputs/reconstruction.npz`.

```bash
tianyi/platforms/MLU_590/lightx2v_wan21_vae/run.sh \
    --video /outputs/clip.mp4 --output /outputs/reconstruction.npz
```

## Evaluation

The evaluator downloads [ten Pexels clips](../../../../evaluation/pexels_reconstruction/fixtures.json). It computes PSNR from the RGB errors across all 17 frames of each clip, then averages the ten scores.

```bash
python3 evaluation/pexels_reconstruction/evaluate_MLU590.py --model lightx2v_wan21_vae
```

Mean PSNR was 29.4044 dB on MLU590 and 29.4041 dB on A100.
