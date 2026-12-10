# LTXV Spatial Upscaler 0.9.7

M001122 doubles the spatial dimensions of an RGB video with the LTX VAE and latent upsampler. The bundled sequence has nine ordered 256 × 160 frames. The command downloads both components from the author’s repository. [Model and license](https://huggingface.co/Lightricks/ltxv-spatial-upscaler-0.9.7)

Example input · [upscale-small](upscale-small/)

```sh
bash tianyi/models/ltxv_spatial_upscaler/run.sh --input-dir /workspace/tianyi/models/ltxv_spatial_upscaler/upscale-small --output-dir /outputs/upscaled
python3 evaluation/davis_spatial_upscale/evaluate.py --model ltxv_spatial_upscaler
```

One A100 scored **0.544792 SSIM** over 495 DAVIS frames. [Evaluation protocol](../../../evaluation/davis_spatial_upscale)
