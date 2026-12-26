# Kandinsky 2.1 image editing

The FP16 decoder and prior use separately pinned revisions. The combined image-to-image pipeline first computes text-conditioned image embeddings and then edits its input at 512 × 512. Each source is converted to RGB and thumbnailed within 768 × 768. The prior uses 25 steps with guidance 4. The decoder uses 100 requested steps, guidance 4 and strength 0.3. Both stages share the fixture’s CPU generator.

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/kandinsky_2_1_img2img/run.sh \
  --image /workspace/tianyi/models/kandinsky_2_1_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model kandinsky_2_1_img2img
```

The single-A100 run used model CPU offload, Diffusers 0.36.0 and Transformers 4.51.3. [Decoder revision](https://huggingface.co/kandinsky-community/kandinsky-2-1/tree/04b366659663bf60deacb96fd3e38f1cb39a3be4) · [Prior revision](https://huggingface.co/kandinsky-community/kandinsky-2-1-prior/tree/b726af62d69111bbf62b5d71bb9d90d9867fbce4)

Archived run `M000987-edit-07` generated and scored 50 images. Its ImgEdit Judge mean was **2.25/5 (0.450)**. The six responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
