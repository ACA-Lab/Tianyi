# Plasmo Woolitize on MetaX C500

Plasmo Woolitize is a Stable Diffusion 1.5 model for knitted and felted wool textures. C500 and A100 use the same FP16 checkpoint, 512 × 512 output, 50 PNDM steps, guidance 7.5, an empty negative prompt, and a seeded CPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned model on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Model weights](https://huggingface.co/plasmo/woolitize/tree/b756ad3874f6124a5be26ee721f99ae7423ebead)

```sh
bash tianyi/platforms/MUXI_C500/plasmo_woolitize/run.sh \
  --prompt 'a felted wool fox in a snowy forest' --seed 42 --output /outputs/fox.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.61250** on C500 and A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model plasmo_woolitize
```
