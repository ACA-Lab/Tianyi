# SDXL InstructPix2Pix 768

The A100 runner loads the published FP16 pipeline with its Euler discrete scheduler, resizes the RGB input to 768 × 768, and applies the editing instruction for 30 steps with text guidance 3.0, image guidance 1.5 and the fixture's CUDA seed. [Model revision](https://huggingface.co/diffusers/sdxl-instructpix2pix-768/tree/06653d47f8d22f2c2205a5884d6a24c5e76d2ca7)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/sdxl_instructpix2pix_768/run.sh \
  --image /workspace/tianyi/models/sdxl_instructpix2pix_768/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model sdxl_instructpix2pix_768
```

Archived run `M000504-edit-01` generated and scored all 50 images. The ImgEdit Judge mean was **2.63/5 (0.526)**. Eleven responses violated the rubric's ordering constraint and retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
