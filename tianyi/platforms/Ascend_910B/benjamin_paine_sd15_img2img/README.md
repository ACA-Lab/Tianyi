# Benjamin Paine SD 1.5 image-to-image on Ascend 910B

Save a photo as `outputs/input.jpg`. Request [model access](https://huggingface.co/benjamin-paine/stable-diffusion-v1-5) and run `hf auth login` on the host before the first download.

```bash
bash tianyi/platforms/Ascend_910B/benjamin_paine_sd15_img2img/run.sh --image /outputs/input.jpg --prompt 'Turn the photo into a watercolor.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model benjamin_paine_sd15_img2img
```
