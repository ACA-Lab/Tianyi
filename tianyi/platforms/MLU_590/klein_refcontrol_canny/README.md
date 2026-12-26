# FLUX.2 Klein RefControl Canny on MLU590

RefControl Canny guides image editing with contours and a color reference.
The runner derives a 512 × 512 Canny map from the reference and supplies it
before the RGB image. It uses the author's `refcontrol` trigger, BF16,
50 steps and guidance 4. The base model and LoRA download from pinned
Hugging Face revisions. Accept the base model license and pass `HF_TOKEN`.
[Author model card](https://huggingface.co/thedeoxen/refcontrol-FLUX.2-klein-9B-reference-canny-lora)

Example input · [castle.jpg](../../../models/klein_refcontrol_canny/castle.jpg)

```bash
tianyi/platforms/MLU_590/klein_refcontrol_canny/run.sh \
  --image /workspace/tianyi/models/klein_refcontrol_canny/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

ImgEdit downloads the same 50 reference images used on A100. The judge
receives the original image and edit instruction.
[ImgEdit protocol](../../../../evaluation/imgedit/README.md)

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model klein_refcontrol_canny
```
