# Photorealistic Fuen v1 on MetaX C500

Photorealistic Fuen v1 generates images from text. C500 shares the original FP16 checkpoint and sampling settings with A100, using 512 × 512 output, 50 DDIM steps, guidance 7.5, and a CPU generator. [Published checkpoint](https://huggingface.co/claudfuen/photorealistic-fuen-v1/tree/24c8c97eec311b2cd5097b5be56e93dcc3a8f40a)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The runner downloads the pinned checkpoint from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/photorealistic_fuen_v1/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

On the same 100 GenEval prompts, the mean category accuracy was **0.59375** on C500 and **0.5875** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model photorealistic_fuen_v1
```
