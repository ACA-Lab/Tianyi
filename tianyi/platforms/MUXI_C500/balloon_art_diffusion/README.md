# Balloon Art Diffusion on MetaX C500

Balloon Art Diffusion generates images in the style of balloon sculptures. C500 reuses the A100 pipeline and its published FP16 weights. Both platforms use 512 × 512 output, 25 PNDM steps, guidance 7.0, and a seeded GPU generator. [Published model](https://huggingface.co/Fictiverse/Stable_Diffusion_BalloonArt_Model/tree/45009776680cd77424d4605b8b17b27ba2757cff)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned weights and configuration from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/balloon_art_diffusion/run.sh \
  --prompt 'a balloon sculpture in the shape of a giraffe' --seed 42 --output /outputs/giraffe.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.60625** on C500 and **0.61875** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model balloon_art_diffusion
```
