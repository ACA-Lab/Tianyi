# Openjourney v4 on MetaX C500

Openjourney v4 is a Stable Diffusion checkpoint for stylized text-to-image generation. Both platforms use FP16 with FP32 VAE decoding, 50 PNDM steps, guidance 7.5, an empty negative prompt and a seeded CPU generator to produce 512 × 512 images. [Model release](https://huggingface.co/prompthero/openjourney-v4/tree/b195ed2d503f3eb29637050a886d77bd81d35f0e)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/openjourney_v4/run.sh \
  --prompt 'A watercolor of a quiet mountain village' --seed 42 --output /outputs/openjourney_v4/village.png
```

The archived [GenEval evaluation](../../../../evaluation/geneval/README.md) scored 0.73125 on C500 and 0.70625 on A100 across the frozen 100 prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openjourney_v4
```
