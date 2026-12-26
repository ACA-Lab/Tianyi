# black-forest-labs FLUX.2-klein-base-4b-nvfp4

The graph loads the publisher’s NVFP4 checkpoint and uses BF16 sampling on A100. Each original RGB image is scaled to one megapixel using nearest-exact interpolation. The model receives the reference and original instruction, then samples with Euler, 20 steps, CFG 5 and CPU-seeded noise. [Model](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4b-nvfp4/tree/e655535fb8c2c148b47308cfa559a86a73273d55) · [Text encoder](https://huggingface.co/Comfy-Org/flux2-klein-4b/tree/5b3abca5c0dc1ecd4eaf3340868d09063fc1c965) · [VAE](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/tree/a3efc24f613ef42d9428af62fdbd6f5fd8856c4a)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/flux2_klein_base_4b_nvfp4_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_base_4b_nvfp4_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model flux2_klein_base_4b_nvfp4_edit
```

Run `M000241-edit-01` scored 50 edits on one A100. The ImgEdit Judge mean was **3.59/5 (0.718)**. The 16 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
