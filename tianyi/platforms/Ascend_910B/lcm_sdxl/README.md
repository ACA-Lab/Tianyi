# LCM SDXL on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads the [weights](https://huggingface.co/latent-consistency/lcm-sdxl) and edits the photo at 1024 × 1024 with strength 0.5.

```bash
bash tianyi/platforms/Ascend_910B/lcm_sdxl/run.sh --image /outputs/input.jpg --prompt 'A watercolor of a fishing village at sunset.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model lcm_sdxl
```
