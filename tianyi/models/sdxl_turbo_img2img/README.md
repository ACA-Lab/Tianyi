# SDXL-Turbo image-to-image

The A100 runner loads the FP16 component variant with its Euler ancestral discrete scheduler and resizes each RGB source to 512 × 512. The archived image-to-image call requests two steps with strength 0.5, guidance 0.0 and the fixture's CUDA seed. [Model revision](https://huggingface.co/stabilityai/sdxl-turbo/tree/71153311d3dbb46851df1931d3ca6e939de83304)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/sdxl_turbo_img2img/run.sh \
  --image /workspace/tianyi/models/sdxl_turbo_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model sdxl_turbo_img2img
```

Archived run `M001909-edit-02` generated and scored all 50 images. Its ImgEdit Judge mean was **2.93/5 (0.586)**. The 19 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
