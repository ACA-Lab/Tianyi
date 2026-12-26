# SD-Turbo image-to-image

The A100 runner loads the FP16 component variant with its Euler discrete scheduler and resizes each RGB source to 512 × 512. The archived image-to-image call requests two steps with strength 0.5, guidance 0.0 and the fixture's CUDA seed. [Model revision](https://huggingface.co/stabilityai/sd-turbo/tree/b261bac6fd2cf515557d5d0707481eafa0485ec2)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/sd_turbo_img2img/run.sh \
  --image /workspace/tianyi/models/sd_turbo_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model sd_turbo_img2img
```

Archived run `M001904-edit-03` generated and scored all 50 images. Its ImgEdit Judge mean was **2.73/5 (0.546)**. The 22 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
