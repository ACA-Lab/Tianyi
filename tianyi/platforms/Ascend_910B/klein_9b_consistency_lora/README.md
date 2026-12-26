# FLUX.2 Klein 9B Consistency LoRA on Ascend 910B

Place `input.jpg` in `outputs/`. The runner loads the [base model](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) and [weights](https://huggingface.co/dx8152/Flux2-Klein-9B-Consistency) with the [A100 settings](../../../models/klein_9b_consistency_lora/config.json). Accept the model license and sign in to Hugging Face before downloading.

```bash
bash tianyi/platforms/Ascend_910B/klein_9b_consistency_lora/run.sh --image /outputs/input.jpg --prompt 'Turn the scene into a watercolor.' --output /outputs/edit.png
```

Evaluate all 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model klein_9b_consistency_lora
```
