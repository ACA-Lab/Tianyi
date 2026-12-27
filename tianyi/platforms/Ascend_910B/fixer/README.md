# NVIDIA Fixer on Ascend 910B

[Fixer](https://huggingface.co/nvidia/Fixer) removes rendering artifacts in one BF16 step. It processes the image at 1024 × 576 and restores its original size.

```bash
bash tianyi/platforms/Ascend_910B/fixer/run.sh --image /workspace/tianyi/models/fixer/render.jpg --output /outputs/fixed.png
```

Only the judge uses the prompts in the 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model fixer
```
