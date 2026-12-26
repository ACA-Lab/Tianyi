# DreamShaper 8 inpainting

The A100 runner loads the release's FP16 Stable Diffusion inpainting pipeline with its DEIS multistep scheduler. Each input is resized to 512 × 512. The ImgEdit50 protocol uses a full-frame white mask, 25 denoising steps, guidance 7.5, strength 1.0 and the fixture's CUDA seed. The scored pipeline disabled the safety checker. [Model revision](https://huggingface.co/Lykon/dreamshaper-8-inpainting/tree/a09e9d0bb9849aaf46c8fc59dfa604796da15a39)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/dreamshaper_8_inpainting/run.sh \
  --image /workspace/tianyi/models/dreamshaper_8_inpainting/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model dreamshaper_8_inpainting
```

Archived run `M001222-edit-158` generated and scored all 50 images. Its ImgEdit Judge mean was **2.25/5 (0.45)**. Eight responses violated the rubric's ordering constraint and retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
