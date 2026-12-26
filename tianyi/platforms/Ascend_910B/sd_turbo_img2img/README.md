# SD-Turbo image-to-image on Ascend 910B

Save a photo as `outputs/input.jpg`. The [weights](https://huggingface.co/stabilityai/sd-turbo) download on first use.

```bash
bash tianyi/platforms/Ascend_910B/sd_turbo_img2img/run.sh --image /outputs/input.jpg --prompt 'Turn the photo into a watercolor.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model sd_turbo_img2img
```
