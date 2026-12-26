# Stable Diffusion 3 Medium Image-to-Image on MetaX C500

Stable Diffusion 3 Medium uses an input photo to guide a new image based on a text prompt.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
Request access to the [weights](https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers)
and sign in to Hugging Face before the first run.

Example input · [castle.jpg](../../../models/sd3_medium_img2img/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/sd3_medium_img2img/run.sh \
  --image /workspace/tianyi/models/sd3_medium_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/result.png
```

The FP16 pipeline resizes the source to 1024×1024. It uses 50 steps,
strength 0.95, guidance 7.5 and an empty negative prompt.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 source images and seeds 42 through 91.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model sd3_medium_img2img
```
