# Qwen Edit 2511 Extract Outfit on Ascend 910B

Save a clothing photo as `outputs/input.jpg`. The runner downloads [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) and the [Extract Outfit LoRA](https://huggingface.co/prithivMLmods/QIE-2511-Extract-Outfit). It adds the flat mockup instruction to your prompt.

```sh
bash tianyi/platforms/Ascend_910B/qwen_edit_extract_outfit/run.sh --image /outputs/input.jpg --prompt 'Keep the original fabric pattern.' --output /outputs/outfit.png
```

Evaluate 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) examples.

```sh
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_extract_outfit
```
