# Azzy on MetaX C500

Azzy is a Stable Diffusion checkpoint for generating character illustrations. C500 reuses the A100 FP16 pipeline and selects eager attention in the CLIP text encoder. Both platforms use 512 × 512 output, 50 PNDM steps, guidance 7.5, and a seeded CPU generator. [Published model](https://huggingface.co/jefsnacker/azzy/tree/d4d5120bf3730eeefbb2466bd38673174bc9bd94)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned model from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/azzy/run.sh \
  --prompt 'an illustrated portrait with a pale green background' --seed 42 --output /outputs/portrait.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.65625** on C500 and **0.65000** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model azzy
```
