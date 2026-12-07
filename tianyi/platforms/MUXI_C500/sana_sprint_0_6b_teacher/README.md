# SANA-Sprint 0.6B Teacher on MetaX C500

SANA-Sprint 0.6B Teacher is a text-to-image model with a Gemma 2 text encoder and DC autoencoder. C500 reuses the A100 SanaPipeline in FP16. The evaluation profile generates 512 × 512 images with 50 DPM-Solver multistep iterations, guidance 7.5, and a seeded CPU generator. [Published checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_0.6B_1024px_teacher_diffusers/tree/f00634c16ca31b8bd68a938516caeac766192fc2)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned Diffusers components from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/sana_sprint_0_6b_teacher/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Both platforms scored **0.925** over the same 100 GenEval prompts. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sana_sprint_0_6b_teacher
```
