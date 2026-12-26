# ImageDream Diffusers port on MetaX C500

ImageDream generates four 256 × 256 views from a reference image and prompt.
The C500 and A100 launchers use the same FP16 weights, 20 DDIM denoising steps
and guidance 7. The seed controls the initial diffusion noise. Image conditioning
also samples from the VAE posterior using the process RNG.
[Checkpoint](https://huggingface.co/dylanebert/multi-view-diffusion/tree/3916e5568b2ee54ea8a81ce4961609158b2c464d)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node.

Example input · [object.png](../../../models/multi_view_diffusion/object.png)

```sh
bash tianyi/platforms/MUXI_C500/multi_view_diffusion/run.sh \
  --image /workspace/tianyi/models/multi_view_diffusion/object.png \
  --prompt 'A ceramic mug' \
  --seed 42
```

The evaluation uses two published ImageDream examples. It scores each generated
view against its reference image using CLIP ViT-L/14 on CPU.
[Evaluation](../../../../evaluation/imagedream_sdxl/README.md)

```sh
python3 -m evaluation.imagedream_sdxl.evaluate_MUXIC500
```
