# SDXL InstructPix2Pix 768 on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads the [weights](https://huggingface.co/diffusers/sdxl-instructpix2pix-768) and resizes the image to 768 × 768 and edits it in 30 steps.

```bash
bash tianyi/platforms/Ascend_910B/sdxl_instructpix2pix_768/run.sh --image /outputs/input.jpg --prompt 'A watercolor of a fishing village at sunset.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model sdxl_instructpix2pix_768
```
