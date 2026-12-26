# 2.5D Toonimies on MetaX C500

2.5D Toonimies generates stylized character illustrations. C500 and A100 use the same checkpoint, with an FP16 text encoder and UNet and an FP32 VAE decoder. Both generate 512 × 512 images with 50 PNDM steps, guidance 7.5, and a seeded CPU generator. [Published checkpoint](https://huggingface.co/Konichan/Archive-Models/tree/92508b35a49ad8c8e10f4d6ab192fab01a5db320)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the checkpoint from Hugging Face and the pinned Stable Diffusion 1.5 pipeline configuration from ModelScope. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/toonimies_2_5d/run.sh \
  --prompt 'a stylized portrait of a gardener in a greenhouse' --seed 42 --output /outputs/gardener.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.58750** on C500 and **0.60000** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model toonimies_2_5d
```
