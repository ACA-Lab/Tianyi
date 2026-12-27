# Peter Omallet Qwen Image Edit InScene on Ascend 910B

Save the source image as `outputs/input.jpg`. The runner resizes it to 512 × 512 and loads [Qwen Image Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) with the [InScene 0.7 adapter](https://huggingface.co/peteromallet/Qwen-Image-Edit-InScene).

```bash
bash tianyi/platforms/Ascend_910B/peteromallet_qwen_edit_inscene/run.sh \
    --image /outputs/input.jpg --prompt 'Place the vase on a wooden table' --output /outputs/edit.png
```

Score the first 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model peteromallet_qwen_edit_inscene
```
