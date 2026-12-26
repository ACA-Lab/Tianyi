# Ovedrive Qwen-Image-Edit-2511 NF4 on MLU590

The 4-bit edition of Qwen-Image-Edit-2511 packs its transformer and Qwen2.5-VL encoder in NF4. It uses the shared MLU NF4 adapter for the packed weights and BF16 for the VAE. [Checkpoint](https://huggingface.co/ovedrive/Qwen-Image-Edit-2511-4bit/tree/ae6ddb7c6620c3a2e97e9ecccdd6cab8745c4806)

Inference downloads the pinned Hugging Face checkpoint on the first run.

Example input · [castle.jpg](../../../models/ovedrive_qwen_edit_2511_nf4/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/ovedrive_qwen_edit_2511_nf4/run.sh \
  --image /workspace/tianyi/models/ovedrive_qwen_edit_2511_nf4/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model ovedrive_qwen_edit_2511_nf4
```

ImgEdit runs 50 edits using the shared A100 settings. Each source is read in RGB at its original size, with 20 steps, true CFG 4, a single-space negative prompt, and CPU-seeded noise.
