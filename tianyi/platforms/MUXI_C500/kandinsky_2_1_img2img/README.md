# Kandinsky 2.1 Image-to-Image on MetaX C500

Kandinsky 2.1 uses a text-conditioned prior and an image decoder to edit a source photo.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads the
[Kandinsky prior](https://huggingface.co/kandinsky-community/kandinsky-2-1-prior/tree/b726af62d69111bbf62b5d71bb9d90d9867fbce4) and
[decoder](https://huggingface.co/kandinsky-community/kandinsky-2-1/tree/04b366659663bf60deacb96fd3e38f1cb39a3be4) from Hugging Face.

Example input · [castle.jpg](../../../models/kandinsky_2_1_img2img/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/kandinsky_2_1_img2img/run.sh \
  --image /workspace/tianyi/models/kandinsky_2_1_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/result.png
```

The runner fits the photo within 768 × 768 pixels and preserves its aspect ratio.
The FP16 prior uses 25 steps. The decoder uses a 100-step schedule with
strength 0.3 and outputs a 512 × 512 image. Both stages use guidance 4.
On C500, MoVQ computes group normalization in FP32 and returns FP16 activations.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 source images and editing instructions with CPU seeds 42–91. The judge scores each edit on three dimensions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model kandinsky_2_1_img2img
```
