# FLUX.2 Klein Base 9B NVFP4 on MetaX C500

FLUX.2 Klein edits a reference image from a text instruction. The shared ComfyUI workflow scales the original image to one megapixel with Lanczos. It uses the publisher's NVFP4 model and small VAE decoder, with BF16 sampling, 20 Euler steps, CFG 5 and CPU-seeded noise. The runner downloads the pinned files on first use. [Model](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9b-nvfp4/tree/29e5d8246f74ce0534c4f0fcaccae4fdf5016de8) · [Text encoder](https://huggingface.co/Comfy-Org/flux2-klein-9b/tree/1138ce884c8e977cdacabe779784fec4426bb3f) · [Small decoder](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/tree/a3efc24f613ef42d9428af62fdbd6f5fd8856c4a)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. Accept the model terms on Hugging Face and provide `HF_TOKEN` with read access. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [castle.jpg](../../../models/flux2_klein_base_9b_nvfp4_edit/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/flux2_klein_base_9b_nvfp4_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_base_9b_nvfp4_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

With the author's small decoder and the same Judge preprocessing, the 50-image score was **0.774** on C500 and **0.790** on A100. The evaluation downloads the fixed ImgEdit subset and Judge. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model flux2_klein_base_9b_nvfp4_edit
```
