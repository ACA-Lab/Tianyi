# InstructPix2Pix

InstructPix2Pix edits an RGB image from a text instruction. It loads the original [Diffusers weights][weights] in FP16 and keeps the source image at its native size. It uses 10 Euler ancestral steps, text guidance 7.0 and image guidance 1.0. Large VAE attention calls split the query into blocks while retaining all keys and values.

Example input · [castle.jpg](../../../models/instruct_pix2pix/castle.jpg)

```bash
tianyi/platforms/MLU_590/instruct_pix2pix/run.sh \
  --image /workspace/tianyi/models/instruct_pix2pix/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

The [ImgEdit evaluation](../../../../evaluation/imgedit/) downloads the 50-image subset and runs ImgEdit Judge on MLU590.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model instruct_pix2pix
```

[weights]: https://huggingface.co/timbrooks/instruct-pix2pix/tree/31519b5cb02a7fd89b906d88731cd4d6a7bbf88d
