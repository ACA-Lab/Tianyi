# Ovedrive Qwen-Image-Edit-2509 NF4 on MLU590

This checkpoint packs the Qwen Image Edit transformer and Qwen2.5-VL encoder in NF4. The MLU adapter reads the original packed weights and runs the NF4 operations on the device. Model CPU offload moves components onto the MLU for computation as needed. The VAE runs in BF16. [Checkpoint](https://huggingface.co/ovedrive/Qwen-Image-Edit-2509-4bit/tree/e5f81ff19f4185ccbb9221fce851dabeb2c69e3c)

Inference downloads the pinned Hugging Face checkpoint on the first run.

Example input · [castle.jpg](../../../models/ovedrive_qwen_edit_2509_nf4/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/ovedrive_qwen_edit_2509_nf4/run.sh \
  --image /workspace/tianyi/models/ovedrive_qwen_edit_2509_nf4/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model ovedrive_qwen_edit_2509_nf4
```

ImgEdit runs 50 edits using the shared A100 settings. Each source is read in RGB at its original size, with 20 steps, true CFG 4, a single-space negative prompt, and CPU-seeded noise.
