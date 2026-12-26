# EimisAnimeDiffusion 1.0v image-to-image on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads the [weights](https://huggingface.co/eimiss/EimisAnimeDiffusion_1.0v) from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/eimis_anime_diffusion_img2img/run.sh --image /outputs/input.jpg --prompt 'Turn the photo into a watercolor.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model eimis_anime_diffusion_img2img
```
