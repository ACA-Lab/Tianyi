# Qwen Edit Anything2Real Alpha

The model receives a 512 × 512 RGB resize of the fixture. The adapter file stores 1,190 tensors with down/up key names. The loader translates those names to PEFT A/B keys. Ten final-block B tensors are absent in the released weights and retain PEFT’s zero initialization, as in the archived run. The adapter weight is 0.8. Sampling uses 30 steps, true CFG 4 and a single-space negative prompt.

Example input · [avatar.png](avatar.png)

```sh
bash tianyi/models/qwen_edit_anything_to_real/run.sh \
  --image /workspace/tianyi/models/qwen_edit_anything_to_real/avatar.png \
  --prompt 'Render this illustration as a photograph. Keep the pose.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_anything_to_real
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded per fixture. The software versions were Diffusers 0.36.0 and Transformers 4.57.1. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e) · [LoRA revision](https://huggingface.co/lrzjason/QwenEdit-Anything2Real_Alpha/tree/8cf3fcc0e440a1e172b66ec383d4e797598cb7d3)

Archived run `M001204-edit-23` generated and scored all 50 images. Its ImgEdit Judge mean was **3.41/5 (0.682)**. The 15 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
