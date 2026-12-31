# Klein 4B Background Remove LoRA on Ascend 910B

Place `input.jpg` in `outputs/`. The runner loads the [base model](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) and [background removal LoRA](https://huggingface.co/fal/flux-2-klein-4B-background-remove-lora) with the [A100 settings](../../../models/klein_background_remove_lora/config.json).

```bash
bash tianyi/platforms/Ascend_910B/klein_background_remove_lora/run.sh --image /outputs/input.jpg --prompt 'Keep the person and remove the scenery.' --output /outputs/edit.png
```

Evaluate all 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model klein_background_remove_lora
```
