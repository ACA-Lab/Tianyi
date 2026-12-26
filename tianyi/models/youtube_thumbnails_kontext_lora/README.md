# YouTube Thumbnails Kontext LoRA

Each RGB image is fitted to 768 × 512 with Lanczos and crop centering (0.5, 0.25). The BF16 FLUX.1 Kontext [dev] pipeline uses model CPU offload, its FlowMatch Euler scheduler, 20 steps and guidance 3.5. It generates 768 × 512 pixels with each fixture's CUDA seed. The archived adapter weight is 0.45. The model receives `Generate youtube thumbnails using text "Your text"` before each fixture instruction. The Judge receives the original instruction. [LoRA revision](https://huggingface.co/fal/Youtube-Thumbnails-Kontext-Dev-LoRA/tree/4a1d36755b323b4acb38244f36f6cd7a6af809c0) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/youtube_thumbnails_kontext_lora/run.sh \
  --image /workspace/tianyi/models/youtube_thumbnails_kontext_lora/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model youtube_thumbnails_kontext_lora
```

Archived run `M000638-edit-20` generated and scored all 50 images. Its ImgEdit Judge mean was **2.86/5 (0.572)**. The 14 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
