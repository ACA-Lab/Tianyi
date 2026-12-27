# FLUX.2 Klein 9B virtual try-off on Ascend 910B

Accept the [Klein Base 9B terms](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) and sign in to Hugging Face. Save a photo as `outputs/person.jpg`. The runner loads the [try-off LoRA](https://huggingface.co/fal/virtual-tryoff-lora) and adds `TRYOFF` to the prompt.

```bash
bash tianyi/platforms/Ascend_910B/klein_virtual_tryoff/run.sh \
  --image /outputs/person.jpg --prompt 'Extract the jacket.' --output /outputs/jacket.png
```

Evaluate on 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) examples at 768 × 1024.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model klein_virtual_tryoff
```
