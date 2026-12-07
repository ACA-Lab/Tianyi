# DreamBooth Avatar on MetaX C500

DreamBooth Avatar is a Stable Diffusion checkpoint for stylized portraits. C500 and A100 use the same FP16 components and generate 512 × 512 images with 50 PNDM steps, guidance 7.5, and a seeded CPU generator. On C500, the FP16 text encoder runs on the CPU and sends its prompt embeddings to the accelerator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned Diffusers weights on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [DreamBooth Avatar weights](https://huggingface.co/lambda/dreambooth-avatar/tree/b737195bb22fc810d54d0ea0c48069a071fe3ff5)

```sh
bash tianyi/platforms/MUXI_C500/dreambooth_avatar/run.sh \
  --prompt 'a stylized portrait of a violinist in a blue jacket' --seed 42 --output /outputs/avatar.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.76250** on both C500 and A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dreambooth_avatar
```
