# DeepGen Image Edit on Ascend 910B

The first run downloads [DeepGen-1.0](https://huggingface.co/deepgenteam/DeepGen-1.0-diffusers).
Save your photo as `outputs/input.jpg`.

```bash
bash tianyi/platforms/Ascend_910B/deepgen_image_edit/run.sh \
    --image /outputs/input.jpg --prompt "Turn the photo into a clay sculpture." \
    --output /outputs/edit.png
```

Run the 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) instructions with seeds 42–91.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model deepgen_image_edit
```
