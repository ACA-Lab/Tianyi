# iOS Emoji Kontext LoRA

The A100 runner uses the BF16 FLUX.1 Kontext [dev] base with model CPU offload and the released LoRA. The runner passes the complete RGB fixture to the pipeline. The scored fixture binding supplied the original image directly to the 512 × 512 generation call. Sampling uses the FlowMatch Euler scheduler, 20 steps, guidance 3.5, a maximum area of 262,144 pixels, disabled automatic resizing and each fixture's CUDA seed. The model receives the prefix `Turn this image into the emoji style of Apple iOS system` followed by the fixture instruction. The Judge receives the original instruction. [LoRA revision](https://huggingface.co/starsfriday/Kontext-Emoji-LoRA/tree/3ac64e323d86ce5268b87676f5ae7e861e26f12f) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/ios_emoji_kontext_lora/run.sh \
  --image /workspace/tianyi/models/ios_emoji_kontext_lora/portrait.jpg \
  --prompt 'Keep the expression and the pose.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model ios_emoji_kontext_lora
```

Archived run `M001952-edit-31` generated and scored all 50 images. Its ImgEdit Judge mean was **2.29/5 (0.458)**. The 3 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
