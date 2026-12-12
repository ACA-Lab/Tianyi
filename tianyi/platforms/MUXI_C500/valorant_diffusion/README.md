# Valorant Diffusion on MetaX C500

Valorant Diffusion is a Stable Diffusion checkpoint for generating stylized character illustrations. C500 and A100 share the pipeline and use the published components in FP16. Both generate 512 × 512 images with 50 PNDM steps, guidance 7.5, and a seeded CPU generator. [Published model](https://huggingface.co/ItsJayQz/Valorant_Diffusion/tree/0e3bc58736c7c0a54d080b5c20f22bf90b9c3d5f)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned weights and configuration from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/valorant_diffusion/run.sh \
  --prompt 'a stylized portrait against a teal background' --seed 42 --output /outputs/portrait.png
```

## Evaluation

The C500 detector scored 78 of 80 single-object prompts and 8 of 20 two-object prompts as correct. The mean of the category scores was **0.68750** on C500 and **0.70625** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model valorant_diffusion
```
