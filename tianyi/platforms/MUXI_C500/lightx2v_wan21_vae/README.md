# LightX2V Wan2.1 VAE on MetaX C500

The Wan2.1 VAE encodes RGB video frames into latents and decodes them back
to video frames. The launcher uses the shared C500 image and downloads the
[LightX2V checkpoint](https://huggingface.co/lightx2v/Autoencoders/blob/02cbfd1a0a336bbd87da49fd8cc155ed11ff123e/Wan2.1_VAE.safetensors)
from Hugging Face. It resizes the first 17 frames to 256 × 256 and runs
both encoding and decoding in FP32.

Place the source clip in `outputs` and run:

```sh
bash tianyi/platforms/MUXI_C500/lightx2v_wan21_vae/run.sh \
  --video /outputs/clip.mp4 --output /outputs/reconstruction.npz
```

The output contains the reconstructed RGB frames as a uint8 array.
The [Pexels evaluation](../../../../evaluation/pexels_reconstruction/README.md)
reports mean reconstruction PSNR across ten clips.

```sh
python3 -m evaluation.pexels_reconstruction.evaluate_MUXIC500 --model lightx2v_wan21_vae
```
