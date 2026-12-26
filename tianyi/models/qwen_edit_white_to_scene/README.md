# Qwen Image Edit 2509 White to Scene

The two adapters are active at weight 1.0, including the 8-step Lightning V1.1 LoRA. Each RGB fixture is resized with Lanczos to fit within 768 × 768 while preserving its aspect ratio. The pipeline renders at 768 × 768 with true CFG 1 and a single-space negative prompt. [Lightning revision](https://huggingface.co/lightx2v/Qwen-Image-Lightning/tree/e74da8d4e71a54b341de86aa9f8d2509165aa513)

Example input · [mug.png](mug.png)

```sh
bash tianyi/models/qwen_edit_white_to_scene/run.sh \
  --image /workspace/tianyi/models/qwen_edit_white_to_scene/mug.png \
  --prompt 'Place the mug on a wooden table near a window.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_white_to_scene
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded for each fixture. The model uses Diffusers 0.36.0, Transformers 4.56.0 and PEFT 0.21.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e) · [LoRA revision](https://huggingface.co/dx8152/Qwen-Image-Edit-2509-White_to_Scene/tree/13cfd04ea8a360f3af35d5b296e1e6513312e315)

Archived run `M000554-edit-26` generated and scored all 50 images. Its ImgEdit Judge mean was **3.63/5 (0.726)**. The 15 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
