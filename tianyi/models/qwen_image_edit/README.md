# Qwen Image Edit

The original BF16 pipeline receives the full RGB fixture and original instruction and derives the output size from the input. Sampling uses 50 steps and true CFG 4.

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/qwen_image_edit/run.sh \
  --image /workspace/tianyi/models/qwen_image_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_image_edit
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded per fixture. The archived software versions were Diffusers 0.36.0 and Transformers 4.57.1. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit/tree/ac7f9318f633fc4b5778c59367c8128225f1e3de)

Archived run `M001660-edit-19` generated and scored all 50 images. Its ImgEdit Judge mean was **3.73/5 (0.746)**. The 12 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
