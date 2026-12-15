# Kandinsky 2.1 Image-to-Image on MetaX C500

Kandinsky 2.1 uses a text-conditioned prior and an image decoder to edit a source photo.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
Place a source photo in `outputs/input.jpg`. The first run downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/kandinsky_2_1_img2img/run.sh \
  --image /outputs/input.jpg --prompt 'Turn this scene into an oil painting.' \
  --seed 42 --output /outputs/result.png
```

The FP16 pipeline uses 25 prior steps and a 100-step decoder schedule with strength 0.3 and guidance 4. On C500, MoVQ computes group normalization in FP32 and returns FP16 activations. The output is 512 × 512.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 source images and editing instructions with CPU seeds 42–91. The judge scores each edit on three dimensions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model kandinsky_2_1_img2img
```
