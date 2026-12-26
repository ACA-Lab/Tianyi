# Paper Cut Diffusion on MetaX C500

Paper Cut Diffusion generates illustrations in a cut-paper style. C500 reuses the A100 Stable Diffusion pipeline with FP16 weights and the bundled VAE. Both platforms use 512 × 512 output, 50 PNDM steps, guidance 7.5, and a seeded CPU generator. [Published checkpoint](https://huggingface.co/Fictiverse/Stable_Diffusion_PaperCut_Model/tree/333275515ece0c1012d63b9c34586853f6a23d5a)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned Diffusers components from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/paper_cut_diffusion/run.sh \
  --prompt 'a cut-paper illustration of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

The 100-prompt GenEval run scored **0.61250** on C500 and **0.60625** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model paper_cut_diffusion
```
