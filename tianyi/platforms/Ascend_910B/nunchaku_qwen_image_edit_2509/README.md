# Nunchaku Qwen-Image-Edit-2509 on Ascend 910B

Save an image as `outputs/input.jpg`. The runner downloads the [INT4 transformer](https://huggingface.co/nunchaku-ai/nunchaku-qwen-image-edit-2509) and [Qwen encoders and VAE](https://huggingface.co/Qwen/Qwen-Image-Edit-2509).

```bash
tianyi/platforms/Ascend_910B/nunchaku_qwen_image_edit_2509/run.sh \
    --image /outputs/input.jpg --prompt 'Turn this scene into a watercolor painting.' \
    --seed 42 --output /outputs/watercolor.png
```

Evaluate the 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) examples.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model nunchaku_qwen_image_edit_2509
```
