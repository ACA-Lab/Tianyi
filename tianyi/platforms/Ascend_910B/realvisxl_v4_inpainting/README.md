# RealVisXL V4.0 inpainting on Ascend 910B

The runner downloads [RealVisXL V4.0](https://huggingface.co/OzzyGT/RealVisXL_V4.0_inpainting) and applies a full-frame mask at 768 × 768. Use a JPEG in `outputs/`.

```bash
bash tianyi/platforms/Ascend_910B/realvisxl_v4_inpainting/run.sh \
    --image /outputs/input.jpg --prompt 'Turn the scene into a watercolor.' --seed 42 --output /outputs/edit.png
```

Evaluate 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) examples with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model realvisxl_v4_inpainting
```
