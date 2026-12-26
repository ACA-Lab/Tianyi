# InstructPix2Pix

The A100 runner passes each original RGB image to the FP16 Stable Diffusion InstructPix2Pix pipeline at its native input dimensions. It constructs the Euler ancestral scheduler from the released configuration and uses 10 denoising steps, text guidance 7.0, image guidance 1.0 and each fixture's CUDA seed. The scored pipeline disabled the safety checker. [Model revision](https://huggingface.co/timbrooks/instruct-pix2pix/tree/31519b5cb02a7fd89b906d88731cd4d6a7bbf88d)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/instruct_pix2pix/run.sh \
  --image /workspace/tianyi/models/instruct_pix2pix/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model instruct_pix2pix
```

Archived run `M002086-edit-03` generated and scored all 50 images. Its ImgEdit Judge mean was **2.59/5 (0.518)**. Eleven responses violated the rubric's ordering constraint and retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
