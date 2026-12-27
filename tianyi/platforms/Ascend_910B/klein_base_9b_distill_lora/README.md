# FLUX.2 Klein Base 9B Distillation LoRA on Ascend 910B

Accept the [Klein Base 9B license](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) and sign in to Hugging Face. The launcher downloads the [distillation LoRA](https://huggingface.co/vafipas663/flux2-klein-base-9b-distill-lora) and applies it at weight 0.3.

```bash
bash tianyi/platforms/Ascend_910B/klein_base_9b_distill_lora/run.sh \
  --image /outputs/input.jpg --prompt 'Turn the scene into a watercolor.' \
  --seed 42 --output /outputs/edit.png
```

Score the 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) edits with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model klein_base_9b_distill_lora
```
