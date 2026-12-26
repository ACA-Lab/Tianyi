# FlyMyAI Qwen Edit 2509 InScene

Inputs are scaled with Lanczos to fit within 768 × 768. The native pipeline determines the output dimensions. Sampling uses 50 steps and true CFG 4.

Example input · [mug.png](mug.png)

```sh
bash tianyi/models/qwen_edit_inscene_2509/run.sh \
  --image /workspace/tianyi/models/qwen_edit_inscene_2509/mug.png \
  --prompt 'Place the mug on a wooden table near a window.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_inscene_2509
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded per fixture. The archived software versions were Diffusers 0.36.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e) · [LoRA revision](https://huggingface.co/flymy-ai/qwen-image-edit-2509-inscene-lora/tree/7ea7771bc3deb9dac125efe2c0c036dbd685ec67)

Archived run `M000674-edit-20` generated and scored all 50 images. Its ImgEdit Judge mean was **3.76/5 (0.752)**. The 15 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
