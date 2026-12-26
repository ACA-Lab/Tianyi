# FlyMyAI Qwen Edit InScene

Inputs are RGB thumbnails fitting within 768 × 768. Lanczos downsamples larger images and smaller images retain their dimensions. The native pipeline determines the output dimensions. Sampling uses 30 steps and true CFG 4.

Example input · [mug.png](mug.png)

```sh
bash tianyi/models/qwen_edit_inscene/run.sh \
  --image /workspace/tianyi/models/qwen_edit_inscene/mug.png \
  --prompt 'Place the mug on a wooden table near a window.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_inscene
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded per fixture. The archived software versions were Diffusers 0.36.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit/tree/ac7f9318f633fc4b5778c59367c8128225f1e3de) · [LoRA revision](https://huggingface.co/flymy-ai/qwen-image-edit-inscene-lora/tree/3857a93a594ea3d5ea4a9cd0c046a5b800f449a4)

Archived run `M000675-edit-36` generated and scored all 50 images. Its ImgEdit Judge mean was **3.85/5 (0.77)**. The 13 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
