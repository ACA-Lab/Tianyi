# Stable Diffusion 2 inpainting

The A100 runner loads the FP16 Diffusers component variant with its nine-channel inpainting UNet and PNDM scheduler. It passes the original RGB source and an equally sized white mask to the pipeline, which preprocesses the images for 512 × 512 inference. Sampling uses 50 steps, guidance 7.5, strength 1.0 and the fixture's CUDA seed. The release omits a safety checker. [Model revision](https://huggingface.co/sd2-community/stable-diffusion-2-inpainting/tree/5f74973cbb64c8568780732c17f43eb269d63a0d)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/sd2_inpainting/run.sh \
  --image /workspace/tianyi/models/sd2_inpainting/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model sd2_inpainting
```

Archived run `M001789-edit-09` generated and scored all 50 images. Its ImgEdit Judge mean was **2.28/5 (0.456)**. Eight responses violated the rubric's ordering constraint and retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
