# Edit-R1 Qwen Image Edit 2509 on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) with the [LoRA](https://huggingface.co/chestnutlzj/Edit-R1-Qwen-Image-Edit-2509).

```bash
bash tianyi/platforms/Ascend_910B/edit_r1_qwen_2509/run.sh --image /outputs/input.jpg --prompt 'Make the sky purple.' --output /outputs/edit.png
```

Score the first 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model edit_r1_qwen_2509
```
