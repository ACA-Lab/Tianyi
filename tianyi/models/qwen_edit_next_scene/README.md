# Qwen Edit 2509 Next Scene

Each RGB fixture is resized to fit 768 × 768 with Lanczos while preserving its aspect ratio. The requested output is 768 × 768. The adapter weight is 0.75. Sampling uses 20 steps and true CFG 4.

Example input · [kitchen-00.jpg](kitchen-00.jpg)

```sh
bash tianyi/models/qwen_edit_next_scene/run.sh \
  --image /workspace/tianyi/models/qwen_edit_next_scene/kitchen-00.jpg \
  --prompt 'Add two people preparing breakfast together in the kitchen.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_next_scene
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded per fixture. The archived software versions were Diffusers 0.36.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e) · [LoRA revision](https://huggingface.co/lovis93/next-scene-qwen-image-lora-2509/tree/9b9da698b8a5370efd875f18b1727cc1119f3863)

Archived run `M001202-edit-38` generated and scored all 50 images. Its ImgEdit Judge mean was **3.55/5 (0.71)**. The 14 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
