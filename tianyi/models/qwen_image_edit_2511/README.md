# Qwen Image Edit 2511

The benchmark passes each frozen RGB fixture in a one-element image list to the complete BF16 2511 pipeline with sequential CPU offload. It uses 40 steps, true CFG 4, guidance 1, a single space as the negative prompt, one output per image and the fixture’s CPU seed. The scored software versions were Diffusers 0.39.0 and Transformers 4.57.1. [Model revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/qwen_image_edit_2511/run.sh \
  --image /workspace/tianyi/models/qwen_image_edit_2511/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_image_edit_2511
```

Archived run `M001662-edit-14` generated and scored all 50 images. Its ImgEdit Judge mean was **3.77/5 (0.754)**. The 13 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
