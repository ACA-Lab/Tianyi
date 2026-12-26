# EimisAnimeDiffusion 1.0v image editing on MetaX C500

[EimisAnimeDiffusion](https://huggingface.co/eimiss/EimisAnimeDiffusion_1.0v/tree/e0ff075fad646119bbbdb8c2d5f6fbb41f5c34a8)
is a Stable Diffusion 1.5 checkpoint for anime illustrations. It edits a
768 × 512 image using FP16 and PNDM. The [A100 settings](../../../models/eimis_anime_diffusion_img2img/config.json)
request 50 steps, strength 0.75 and guidance 7.5, with the safety checker disabled.

## Inference

[Build the shared image](../README.md#setup) and set `MUXI_RENDER_DEVICE`
to your assigned card. Follow the [one-time table export](../ctm_lsun_bedroom/README.md#inference)
to put `a100-trig.npz` and `ctm/` in `outputs/`. Inference uses the first
table for the VAE and diffusion noise. The launcher downloads the weights
from Hugging Face.

Example input · [castle.jpg](../../../models/eimis_anime_diffusion_img2img/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/eimis_anime_diffusion_img2img/run.sh \
  --image /workspace/tianyi/models/eimis_anime_diffusion_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/anime.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 source images
and seeds 42–91. The Judge uses the rounding tables in `outputs/ctm/`
and requires an AVX-512 host CPU.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model eimis_anime_diffusion_img2img
```
