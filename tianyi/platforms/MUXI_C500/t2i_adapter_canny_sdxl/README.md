# T2I-Adapter Canny for SDXL on MetaX C500

T2I-Adapter guides Stable Diffusion XL with the edges of a source image.
The text prompt controls the new appearance. The C500 runner uses the A100
Canny preprocessor and sampling settings with native PyTorch attention.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) to build the
shared image and select a card. The first run downloads the
[Canny adapter](https://huggingface.co/TencentARC/t2i-adapter-canny-sdxl-1.0/tree/2d7244ba45ded9129cfbf8e96a4befb7f6094210),
[SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b)
and [FP16 VAE](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/tree/207b116dae70ace3637169f1ddd2434b91b3a8cd)
from Hugging Face.

Example input · [castle.jpg](../../../models/t2i_adapter_canny_sdxl/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/t2i_adapter_canny_sdxl/run.sh \
  --image /workspace/tianyi/models/t2i_adapter_canny_sdxl/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

The runner detects edges at resolution 384 and scales the map to a
1024-pixel short side. It writes the edited image to `outputs/edit.png`.

## Evaluation

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model t2i_adapter_canny_sdxl
```

[ImgEdit Judge](../../../../evaluation/imgedit/README.md) compares all 50
edits with the original photos and instructions.
