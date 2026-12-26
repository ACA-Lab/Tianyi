# Isometric Game Assets Kontext LoRA

This model converts an input image to a 2D illustration of an isometric game asset. The A100 runner uses the BF16 FLUX.1 Kontext [dev] base with model CPU offload and the released LoRA. Each RGB input is center-cropped and resized to 512 × 512 with Lanczos. Sampling uses the FlowMatch Euler scheduler, 20 steps, guidance 3.5, a maximum area of 262,144 pixels, disabled automatic resizing and each fixture's CUDA seed. The model receives the prefix `Create 3D game asset, isometric view version` followed by the fixture instruction. The Judge receives the original instruction. [LoRA revision](https://huggingface.co/fal/3D-Game-Assets-Kontext-Dev-LoRA/tree/9051b7576e64adbb0c7ec8c53321de580bdda2de) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/isometric_game_assets_kontext_lora/run.sh \
  --image /workspace/tianyi/models/isometric_game_assets_kontext_lora/castle.jpg \
  --prompt 'An isometric model of the castle.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model isometric_game_assets_kontext_lora
```

The released checkpoint contains a rank-16 output projection. The archived loader supplied two all-zero LoRA tensors for the missing final adaptive normalization branch required by the pinned Diffusers converter.

Archived run `M000619-edit-23` generated and scored all 50 images. Its ImgEdit Judge mean was **2.43/5 (0.486)**. The 10 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
