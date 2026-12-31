# ThisPerson on Ascend 910B

The runner downloads [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) and the [ThisPerson LoRA](https://huggingface.co/AmirKerr/ThisPerson). It resizes the input to 512 × 512 and applies the adapter at weight 0.8.

```bash
bash tianyi/platforms/Ascend_910B/qwen_edit_thisperson/run.sh --image /outputs/input.jpg \
    --prompt 'Give the person a blue scarf.' --output /outputs/edit.png
```

On the 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests, the normalized Judge score was **0.694** on 910B and **0.700** on A100.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_thisperson
```
