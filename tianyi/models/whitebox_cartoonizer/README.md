# White-box Cartoonizer

The published TensorFlow SavedModel accepts one image. It converts RGB to BGR, limits the shorter edge to 720 pixels using OpenCV area interpolation, and crops the bottom and right to multiples of eight before normalizing intensities to [−1, 1]. The `serving_default` signature yields the cartoonized image. The model has no prompt or seed input. [Model and preprocessing](https://huggingface.co/sayakpaul/whitebox-cartoonizer/tree/c880046530255a7e07c2f430ef5948e869bb0dcf)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/whitebox_cartoonizer/run.sh \
  --image /workspace/tianyi/models/whitebox_cartoonizer/castle.jpg \
  --prompt 'Turn the castle into a cartoon.' \
  --seed 42 --output /outputs/edited.png
```

The shared launcher requires a prompt. This model uses only the image inputs.

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model whitebox_cartoonizer
```

Run `M001779-edit-17` used TensorFlow 2.17.1 on one A100-SXM4-40GB. ImgEdit Judge compared all 50 outputs to the original editing instructions and scored them **1.99/5 (0.398)**. The six responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
