# Stable Diffusion 2.1 Base on MetaX C500

Stable Diffusion 2.1 Base generates 512 × 512 images from text. The C500
launcher uses the same FP16 weights, PNDM scheduler, 20 steps and guidance
7.5 as A100. The C500 CLIP text encoder uses the SDPA causal flag for the
same triangular attention mask. The first run downloads the published
checkpoint. [Model weights](https://huggingface.co/sd2-community/stable-diffusion-2-1-base)

Run inference from the repository root with the shared MUXI C500 image.

```sh
bash tianyi/platforms/MUXI_C500/stable_diffusion_2_1_base/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The evaluator uses the same 100 GenEval prompts and seeds as A100. The archived
mean category accuracy was 0.6500 on A100 and 0.6375 on C500. The C500 launcher
scored 0.63125 when rerun on all 100 prompts.
[GenEval dataset and setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model stable_diffusion_2_1_base
```
