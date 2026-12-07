# Realistic Vision v2.0 on MetaX C500

Realistic Vision v2.0 is a Stable Diffusion checkpoint for photorealistic text-to-image generation. Both platforms use the released FP16 components, 25 PNDM steps, guidance 7.5 and a seeded GPU generator to produce 512 × 512 images. [Model release](https://huggingface.co/SG161222/Realistic_Vision_V2.0/tree/aaa388343c7f35f6416eea9d29574a4d1ad59817)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher retrieves the model components from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/realistic_vision_v2_0/run.sh \
  --prompt 'A photo of a bench in a city park' --seed 42 --output /outputs/realistic_vision_v2_0/bench.png
```

The archived [GenEval evaluation](../../../../evaluation/geneval/README.md) scored 0.74375 on C500 and 0.73750 on A100 across the frozen 100 prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realistic_vision_v2_0
```
