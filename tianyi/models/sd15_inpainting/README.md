# Stable Diffusion 1.5 inpainting

The A100 runner loads the FP16 Diffusers component variant with its nine-channel inpainting UNet and DDIM scheduler. It passes the original RGB source and an equally sized white mask to the pipeline, which preprocesses the images for 512 × 512 inference. Sampling uses 50 steps, guidance 7.5, strength 1.0 and the fixture's CUDA seed. The scored run disabled the safety checker. [Model revision](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting/tree/8a4288a76071f7280aedbdb3253bdb9e9d5d84bb)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/sd15_inpainting/run.sh \
  --image /workspace/tianyi/models/sd15_inpainting/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model sd15_inpainting
```

Archived run `M001937-edit-11` generated and scored all 50 images. Its ImgEdit Judge mean was **2.37/5 (0.474)**. Nine responses violated the rubric's ordering constraint and retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
