# Qwen2VL-Flux on Ascend 910B

Use the [Qwen2VL-Flux checkpoint](https://huggingface.co/Djrango/Qwen2vl-Flux) in variation mode at 1:1. Save the source as `outputs/input.jpg`.

```bash
bash tianyi/platforms/Ascend_910B/qwen2vl_flux/run.sh --image /outputs/input.jpg --prompt "Paint the scene in watercolor" --output /outputs/edit.png
```

Evaluate the 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) instructions.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen2vl_flux
```
