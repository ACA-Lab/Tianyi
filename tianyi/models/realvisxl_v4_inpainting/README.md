# RealVisXL V4.0 inpainting

The A100 runner uses the FP16 Diffusers SDXL inpainting components and Euler discrete scheduler. It resizes each source to 768 × 768 and applies a full-frame white mask. The 50 examples use 25 steps, guidance 7.0, strength 0.9999, the fixture's CUDA seed and the archived negative prompt `blurry, deformed, duplicate hydrant, low quality`. [Model revision](https://huggingface.co/OzzyGT/RealVisXL_V4.0_inpainting/tree/d96a5d31bda33a1295cac59cae975b5ac4875339)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/realvisxl_v4_inpainting/run.sh \
  --image /workspace/tianyi/models/realvisxl_v4_inpainting/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model realvisxl_v4_inpainting
```

Archived run `M001515-edit-23` generated and scored all 50 images. Its ImgEdit Judge mean was **2.55/5 (0.51)**. Fifteen responses violated the rubric's ordering constraint and retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
