# QuantFunc Nunchaku Qwen-Image-Edit-2511 on Ascend 910B

Save an image as `outputs/input.jpg`. The runner downloads the [INT4 transformer](https://huggingface.co/QuantFunc/Nunchaku-Qwen-Image-EDIT-2511) and [Qwen encoders and VAE](https://huggingface.co/Qwen/Qwen-Image-Edit-2511).

```bash
tianyi/platforms/Ascend_910B/quantfunc_nunchaku_qwen_image_edit_2511/run.sh \
    --image /outputs/input.jpg --prompt 'Turn this scene into a watercolor painting.' \
    --seed 42 --output /outputs/watercolor.png
```

Evaluate the 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) examples.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model quantfunc_nunchaku_qwen_image_edit_2511
```
