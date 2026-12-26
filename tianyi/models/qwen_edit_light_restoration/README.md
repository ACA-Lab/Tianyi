# Qwen Image Edit 2509 Light Restoration

The archived run loaded the V2 light-restoration LoRA after enabling sequential CPU offload. The RGB fixture is resized with Lanczos to fit within 512 × 512 and its contrast is multiplied by 1.8. The pipeline receives a one-element image list and uses 20 steps, true CFG 4 and guidance 1. The negative prompt is recorded in the model configuration.

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/qwen_edit_light_restoration/run.sh \
  --image /workspace/tianyi/models/qwen_edit_light_restoration/portrait.jpg \
  --prompt 'Light the face with soft daylight from the left.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_light_restoration
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded for each fixture. The model uses Diffusers 0.36.0, Transformers 4.56.0 and PEFT 0.21.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e) · [LoRA revision](https://huggingface.co/dx8152/Qwen-Image-Edit-2509-Light_restoration/tree/ec37e0648c491f533456f801ac9aac936af3c3aa)

Archived run `M000551-edit-10` generated and scored all 50 images. Its ImgEdit Judge mean was **3.41/5 (0.682)**. The 17 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
