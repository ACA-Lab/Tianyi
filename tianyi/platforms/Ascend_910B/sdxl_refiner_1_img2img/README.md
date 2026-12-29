# SDXL Refiner 1.0 on Ascend 910B

The [refiner](https://huggingface.co/stabilityai/stable-diffusion-xl-refiner-1.0) takes an RGB image directly. Put `input.jpg` in `outputs/`.

```sh
bash tianyi/platforms/Ascend_910B/sdxl_refiner_1_img2img/run.sh \
    --image /outputs/input.jpg --prompt 'Turn the scene into a watercolor.' --seed 42 --output /outputs/edit.png
python3 -m evaluation.imgedit.evaluate_ascend910b --model sdxl_refiner_1_img2img
```

On 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) examples, the mean Judge score was **2.65/5** on 910B and **2.62/5** on A100.
