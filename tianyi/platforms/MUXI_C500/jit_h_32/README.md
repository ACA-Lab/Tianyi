# JiT-H/32 on MetaX C500

[JiT-H/32](https://huggingface.co/BiliSakura/JiT-diffusers/tree/main/JiT-H-32) generates a 512 × 512 image from an ImageNet class label. Both platforms use FP32 and the [same sampling settings](../../../models/jit_h_32/config.json) for 50 Heun steps, guidance 2.3 and shift 4.0.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the model from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/jit_h_32/run.sh --class-label "golden retriever" --seed 42 --output-dir /outputs/jit_h_32
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) compares 100 generated images with the 50 golden retriever photos in the ImageNet validation split.

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model jit_h_32
```
