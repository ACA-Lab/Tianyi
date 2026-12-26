# Benjamin Paine SD 1.5 inpainting

The A100 runner downloads the 13 Diffusers components and configuration files used by the scored pipeline from their frozen ModelScope revision. It resizes each source to 512 × 512 and gives the inpainting pipeline a white mask covering the full frame. The 50 benchmark examples supply an image and editing instruction without an annotated mask. The archived FP16 pipeline used DDIM, 25 steps, guidance 7.5, strength 1.0 and each fixture's CUDA seed. It disabled the safety checker. [Model revision](https://modelscope.cn/models/benjamin-paine/stable-diffusion-v1-5-inpainting/files?Revision=b172781ee74ec5d779712cc00cd9bd620b318610)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/benjamin_paine_sd15_inpainting/run.sh \
  --image /workspace/tianyi/models/benjamin_paine_sd15_inpainting/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model benjamin_paine_sd15_inpainting
```

Archived run `M000201-edit-10` generated and scored all 50 images. The ImgEdit Judge mean was **2.33/5 (0.466)**. Eight responses violated the rubric's ordering constraint and retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
