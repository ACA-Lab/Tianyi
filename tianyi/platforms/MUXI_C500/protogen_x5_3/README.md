# Protogen x5.3

Protogen x5.3 is a Stable Diffusion checkpoint for text-to-image generation. The C500 launcher uses the same loader and bundled VAE as A100. Both platforms generate 512 × 512 images in FP16 with 25 PNDM steps, guidance 7.5, and a seeded device generator. [Published model](https://huggingface.co/darkstorm2150/Protogen_x5.3_Official_Release/tree/9c70c6edf4ed07460b9d6859d42340c3b9c22a83)

Build the shared C500 image and select the assigned render node. The launcher downloads the pinned checkpoint from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```bash
bash tianyi/platforms/MUXI_C500/protogen_x5_3/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The evaluator runs the first 100 public GenEval prompts in order using seeds 42 through 141. The accepted C500 run scored **0.71875** with 79/80 single-object and 9/20 two-object prompts correct. [Evaluation protocol](../../../../evaluation/geneval/README.md)

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model protogen_x5_3
```
