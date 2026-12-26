# T2I-Adapter Canny for SDXL

Each RGB input is resized to a 64-pixel grid using detection resolution 384. Canny thresholds 100 and 200 produce the edge map, which is then converted to RGB and resampled to the 1024-resolution grid. These operations reproduce the 50 condition maps from the archived controlnet-aux 0.0.7 preprocessor. The Judge receives the original image and edit prompt. [Adapter revision](https://huggingface.co/TencentARC/t2i-adapter-canny-sdxl-1.0/tree/2d7244ba45ded9129cfbf8e96a4befb7f6094210)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/t2i_adapter_canny_sdxl/run.sh \
  --image /workspace/tianyi/models/t2i_adapter_canny_sdxl/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model t2i_adapter_canny_sdxl
```

The FP16 SDXL pipeline uses the fixed FP16 VAE, Euler ancestral scheduler and xFormers attention. Each request uses 30 steps, guidance 7.5, adapter conditioning scale 0.8 and its own CUDA seed. [Base revision](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b) · [VAE revision](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/tree/207b116dae70ace3637169f1ddd2434b91b3a8cd)

Archived run `M002047-edit-05` scored 50 images on one A100. Its ImgEdit Judge mean was **2.70/5 (0.540)**. Thirteen responses violated the rubric’s ordering constraint and retained their recorded scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
