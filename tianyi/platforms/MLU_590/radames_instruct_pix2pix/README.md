# Radames InstructPix2Pix on MLU590

[Radames InstructPix2Pix](https://huggingface.co/radames/instruct-pix2pix-img2img/tree/d984c358e5297da5385b7b807d2af7bf7f86aed4) edits an image from a text instruction. The runner downloads the pinned FP16 checkpoint, applies the input's EXIF orientation, and uses 10 Euler ancestral steps with text guidance 7.5 and image guidance 1.0. Large images use query blocks in the VAE to bound memory.

## Inference

Example input · [castle.jpg](../../../models/radames_instruct_pix2pix/castle.jpg)

```bash
tianyi/platforms/MLU_590/radames_instruct_pix2pix/run.sh \
  --image /workspace/tianyi/models/radames_instruct_pix2pix/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model radames_instruct_pix2pix
```

The 50 archived ImgEdit cases scored 0.494 on MLU590 and 0.512 on A100.
