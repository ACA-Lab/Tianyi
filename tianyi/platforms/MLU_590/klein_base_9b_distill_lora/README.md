# FLUX.2 Klein Base 9B Distillation LoRA on MLU590

This LoRA edits a source image according to a text instruction. The launcher downloads the pinned base and BF16 adapter from Hugging Face. Accept the FLUX.2 Klein base model's license before running. Inference uses adapter strength 0.3, 50 denoising steps and guidance 4 to produce a 1024 × 1024 image. Model CPU offload moves each pipeline component to the MLU when it is needed.

## Inference

Example input · [castle.jpg](../../../models/klein_base_9b_distill_lora/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/klein_base_9b_distill_lora/run.sh \
  --image /workspace/tianyi/models/klein_base_9b_distill_lora/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model klein_base_9b_distill_lora
```

The evaluator downloads the 50 ImgEdit fixtures and passes each original RGB image and instruction to the model. The archived ImgEdit Judge scores were 0.778 on MLU590 and 0.752 on A100. Results are written below `outputs/klein_base_9b_distill_lora/imgedit50-mlu590/`. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
