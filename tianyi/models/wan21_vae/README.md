# Wan 2.1 video VAE

The FP32 WanVAE encodes and decodes nine RGB frames at 256 × 256 on one A100. On the 15 DAVIS validation clips it scored **24.758419 dB** mean reconstruction PSNR before video encoding. [Checkpoint](https://huggingface.co/wangkanai/wan21-vae/tree/c8df74e1c6566116f0c060a2d0136847ccc49b6f) · [ComfyUI WanVAE](https://github.com/Comfy-Org/ComfyUI/blob/93810483a4739a1588236919a3128d3070244146/comfy/ldm/wan/vae.py) · [Evaluation](../../../evaluation/davis_video_vae/README.md)

Example input · [road-motion.mp4](road-motion.mp4)

```sh
bash tianyi/models/wan21_vae/run.sh --input /workspace/tianyi/models/wan21_vae/road-motion.mp4 --output /outputs/reconstructed.mp4
python3 evaluation/davis_video_vae/evaluate.py --model wan21_vae
```
