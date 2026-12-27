# Qwen Edit 2511 Hyper-Realistic Portrait on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) and the [portrait LoRA](https://huggingface.co/prithivMLmods/Qwen-Image-Edit-2511-Hyper-Realistic-Portrait).

```bash
bash tianyi/platforms/Ascend_910B/qwen_edit_2511_hyper_realistic_portrait/run.sh --image /outputs/input.jpg --prompt 'with soft window light' --output /outputs/edit.png
```

The model prepends “Transform into a hyper-realistic face portrait” to each prompt. Scoring uses the original instructions from the first 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_2511_hyper_realistic_portrait
```
