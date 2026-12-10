# Borderlands on MetaX C500

Borderlands is a Stable Diffusion text-to-image checkpoint for stylized
illustration. Both platforms use the same FP16 weights, PNDM scheduler,
50 denoising steps, guidance 7.5, and CPU seed generator for 512 × 512 images.
[Published checkpoint](https://huggingface.co/PublicPrompts/borderlands/tree/81b50a70533828275796bda7715cc09200f3fbab)

## Inference

Build the shared C500 image and select the allocated render node. The launcher
fetches the pinned weights on the first run.
[C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/borderlands/run.sh \
  --prompt 'a stylized illustration of a bench' --seed 42 \
  --output /outputs/borderlands.png
```

## Evaluation

Both platforms use the same 100 frozen GenEval prompts and seeds. The
archived mean category accuracy was **0.625** on each platform.
[GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model borderlands
```
