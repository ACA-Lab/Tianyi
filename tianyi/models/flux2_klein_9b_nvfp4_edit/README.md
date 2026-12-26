# black-forest-labs FLUX.2-klein-9b-nvfp4

The graph loads the publisher’s NVFP4 checkpoint and uses BF16 sampling on A100. Each original RGB image is scaled to one megapixel using nearest-exact interpolation. The model receives the reference and original instruction, then samples with Euler, 4 steps, CFG 1 and CPU-seeded noise. [Model](https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-nvfp4/tree/fc37b45e6c3a8c525b92c1c304a4411f97b37d90) · [Text encoder](https://huggingface.co/Comfy-Org/flux2-klein-9b/tree/1138ce884c8e977cdacacbe779784fec4426bb3f) · [VAE](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/tree/a3efc24f613ef42d9428af62fdbd6f5fd8856c4a)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/flux2_klein_9b_nvfp4_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_9b_nvfp4_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model flux2_klein_9b_nvfp4_edit
```

Run `M000238-edit-03` scored 50 edits on one A100. The ImgEdit Judge mean was **3.93/5 (0.786)**. The 13 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
