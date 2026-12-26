# nhathoangfoto Flux.2-Klein-9B-Mannequin

The graph loads the Mannequin adapter at weight 1 on the 9B Klein base. Each original RGB image is scaled to one megapixel using nearest-exact interpolation. The model receives the reference and original instruction, then samples with Euler, 4 steps, CFG 1 and CPU-seeded noise. [Model](https://huggingface.co/nhathoangfoto/Flux.2-Klein-9B-Mannequin/tree/c909b6ec31ff07dcc58be94e8419df50a480cf8d) · [Text encoder](https://huggingface.co/Comfy-Org/Flux-2-Klein-9B/tree/1138ce884c8e977cdacacbe779784fec4426bb3f) · [VAE](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/tree/a3efc24f613ef42d9428af62fdbd6f5fd8856c4a)

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/flux2_klein_9b_mannequin/run.sh \
  --image /workspace/tianyi/models/flux2_klein_9b_mannequin/portrait.jpg \
  --prompt 'Change the background to a garden.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model flux2_klein_9b_mannequin
```

Run `M001336-edit-04` scored 50 edits on one A100. The ImgEdit Judge mean was **4.00/5 (0.800)**. The 11 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
