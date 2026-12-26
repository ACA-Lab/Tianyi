# FLUX.1 Kontext Dev FP8 on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads the [FP8 checkpoint](https://huggingface.co/6chan/flux1-kontext-dev-fp8) from Hugging Face and the encoders and VAE from [ModelScope](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev).

```bash
bash tianyi/platforms/Ascend_910B/flux1_kontext_dev_fp8/run.sh --image /outputs/input.jpg --prompt 'Turn the photo into a watercolor.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model flux1_kontext_dev_fp8
```
