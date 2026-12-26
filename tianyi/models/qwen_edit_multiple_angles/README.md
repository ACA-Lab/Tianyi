# Qwen Edit 2509 Multiple Angles

The two adapters are active at weight 1.0, including the 8-step Lightning V1.1 LoRA. Each RGB fixture is resized with Lanczos to fit within 896 × 512 while preserving its aspect ratio. The pipeline renders at 896 × 512 with true CFG 1 and a single-space negative prompt. [Lightning revision](https://huggingface.co/lightx2v/Qwen-Image-Lightning/tree/e74da8d4e71a54b341de86aa9f8d2509165aa513)

Example input · [mug.png](mug.png)

```sh
bash tianyi/models/qwen_edit_multiple_angles/run.sh \
  --image /workspace/tianyi/models/qwen_edit_multiple_angles/mug.png \
  --prompt 'Place the mug on a wooden table near a window.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_multiple_angles
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded for each fixture. The model uses Diffusers 0.36.0, Transformers 4.56.0 and PEFT 0.21.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e) · [LoRA revision](https://huggingface.co/dx8152/Qwen-Edit-2509-Multiple-angles/tree/c342b0e746c3a3275af1a4a0c6ae78e0e4802531)

Archived run `M000548-edit-47` generated and scored all 50 images. Its ImgEdit Judge mean was **3.51/5 (0.702)**. The 14 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
