# LongCat-Image-Dev on MetaX C500

LongCat-Image-Dev generates images from text using a diffusion transformer and a Qwen2.5-VL text encoder. Both platforms load the BF16 release with CPU offload and generate 1344 × 768 images with a seeded CPU generator, 50 flow-matching Euler steps and guidance 4. CFG renormalization is enabled and prompt rewriting is disabled. [Published checkpoint](https://huggingface.co/meituan-longcat/LongCat-Image-Dev/tree/36a7c435b5e3f707bb23507327460b01158051ba)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/longcat_image_dev/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/longcat_image_dev/bench.png
```

The same 100 [GenEval prompts](../../../../evaluation/geneval/README.md) scored 0.9125 on C500 and 0.925 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model longcat_image_dev
```
