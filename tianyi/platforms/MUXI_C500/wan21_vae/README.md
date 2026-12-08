# Wan 2.1 VAE on MetaX C500

Wan 2.1 VAE encodes video frames into latents and decodes them back to RGB. This setup reconstructs the first nine frames at 256 × 256 in FP32 on both platforms. [Model weights](https://huggingface.co/wangkanai/wan21-vae/tree/c8df74e1c6566116f0c060a2d0136847ccc49b6f)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICE` to the allocated render node, and place `input.mp4` in the directory mounted as `/outputs`.

```sh
bash tianyi/platforms/MUXI_C500/wan21_vae/run.sh \
  --input /outputs/input.mp4 --output /outputs/reconstructed.mp4
```

The [DAVIS evaluation](../../../../evaluation/davis_video_vae/README.md) scores 15 clips. PSNR uses the reconstructed RGB values before MP4 encoding.

```sh
python3 -m evaluation.davis_video_vae.evaluate_MUXIC500 --model wan21_vae
```
