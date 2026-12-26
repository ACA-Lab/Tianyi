# Qwen Image Edit 2509 Relight

The two adapters are active at weight 1.0, including the 8-step Lightning V1.1 LoRA. Each RGB fixture is resized with Lanczos to fit within 896 × 512 while preserving its aspect ratio. The pipeline renders at 896 × 512 with true CFG 1 and a single-space negative prompt. [Lightning revision](https://huggingface.co/lightx2v/Qwen-Image-Lightning/tree/e74da8d4e71a54b341de86aa9f8d2509165aa513)

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/qwen_edit_relight/run.sh \
  --image /workspace/tianyi/models/qwen_edit_relight/portrait.jpg \
  --prompt 'Light the face with soft daylight from the left.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_relight
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded for each fixture. The model uses Diffusers 0.36.0, Transformers 4.56.0 and PEFT 0.21.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e) · [LoRA revision](https://huggingface.co/dx8152/Qwen-Image-Edit-2509-Relight/tree/f0d2f0b55c7b222c425ca3a7bf80ae7110bf2aae)

Archived run `M000552-edit-15` generated and scored all 50 images. Its ImgEdit Judge mean was **3.72/5 (0.744)**. The 16 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
