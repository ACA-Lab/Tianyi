# FLUX.2 Klein 9B Consistency LoRA on MLU590

This LoRA edits an RGB reference according to a text instruction. The script
uses the same FLUX.2 Klein 9B weights and Consistency adapter as A100. The
adapter weight is 0.8. A single MLU590 loads the BF16 pipeline and renders
1024 × 1024 images in four steps with guidance 1 and a device-local seed.
Accept the base model's Hugging Face license before downloading the weights.
[Base and adapter revisions](../../../models/klein_9b_consistency_lora/README.md)

Example input · [castle.jpg](../../../models/klein_9b_consistency_lora/castle.jpg)

```bash
MLU_CARD=0 tianyi/platforms/MLU_590/klein_9b_consistency_lora/run.sh \
  --image /workspace/tianyi/models/klein_9b_consistency_lora/castle.jpg \
  --prompt 'Turn the castle into a pencil drawing.' \
  --seed 42 --output /outputs/edited.png
```

```bash
MLU_CARD=0 python3 evaluation/imgedit/evaluate_MLU590.py --model klein_9b_consistency_lora
```

The evaluation downloads the 50 pinned ImgEdit fixtures and scores the edits
with the ImgEdit Judge. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
