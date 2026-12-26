# Ostris Qwen Green-Screen Inpainting

The author's LoRA marks the editable region in green. The ImgEdit50 contract makes the entire frame editable for all 50 inputs, so the edit pipeline receives a solid green 512 × 512 image and the original instruction. The Judge still evaluates each output against the original source. This score therefore measures full-frame generation under that masking policy.

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/qwen_green_screen_inpainting/run.sh \
  --image /workspace/tianyi/models/qwen_green_screen_inpainting/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_green_screen_inpainting
```

The BF16 Qwen Image Edit base uses the inpainting adapter at weight 1, sequential CPU offload, 16 steps, guidance 4, true CFG 4, a single-space negative prompt and a CPU generator. [Adapter revision](https://huggingface.co/ostris/qwen_image_edit_inpainting/tree/b01f12fa47ee422a81be9850c6571b0daea11ee2) · [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit/tree/ac7f9318f633fc4b5778c59367c8128225f1e3de)

Archived run `M001488-edit-11` scored 50 images on one A100. Its ImgEdit Judge mean was **2.93/5 (0.586)**. Twelve responses violated the rubric’s ordering constraint and retained their recorded scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
