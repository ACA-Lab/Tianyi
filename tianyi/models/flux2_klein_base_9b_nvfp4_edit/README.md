# black-forest-labs FLUX.2-klein-base-9b-nvfp4

The graph loads the publisher’s NVFP4 checkpoint and uses BF16 sampling on A100. Each original RGB image is scaled to one megapixel using lanczos interpolation. The model receives the reference and original instruction, then samples with Euler, 20 steps, CFG 5 and CPU-seeded noise. [Model](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9b-nvfp4/tree/29e5d8246f74ce0534c4f0fcaccae4fdf5016de8) · [Text encoder](https://huggingface.co/Comfy-Org/flux2-klein-9b/tree/1138ce884c8e977cdacacbe779784fec4426bb3f) · [VAE](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/tree/a3efc24f613ef42d9428af62fdbd6f5fd8856c4a)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/flux2_klein_base_9b_nvfp4_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_base_9b_nvfp4_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model flux2_klein_base_9b_nvfp4_edit
```

Run `M000244-edit-03` scored 50 edits on one A100. The ImgEdit Judge mean was **3.95/5 (0.790)**. The 11 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
