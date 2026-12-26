# Disney Pixar Cartoon on MetaX C500

Disney Pixar Cartoon is a Stable Diffusion checkpoint for cartoon-style text-to-image generation. C500 reuses the A100 FP16 pipeline and adapts dense 3 × 3 UNet convolutions with a separate FP16 bias addition. Both platforms use 512 × 512 output, 50 PNDM steps, guidance 7.5, an empty negative prompt, and a seeded CPU generator. [Published checkpoint](https://huggingface.co/stablediffusionapi/disney-pixar-cartoon/tree/f1c0c890f17b66ac9c5d16c3024a22a532d44d40)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned Diffusers components from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/disney_pixar_cartoon/run.sh \
  --prompt 'a cartoon illustration of a fox on a bicycle' \
  --seed 42 --output /outputs/fox.png
```

## Evaluation

Mean category accuracy was **0.58750** on both C500 and A100 over the same 100 GenEval prompts. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model disney_pixar_cartoon
```
