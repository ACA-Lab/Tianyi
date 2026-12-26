# Flex.1-alpha on MetaX C500

Flex.1-alpha is a text-to-image model based on FLUX. Both platforms load the
same checkpoint and ComfyUI workflow. The workflow generates a 1024 × 1024
image in 28 Euler steps with Flux guidance 3.5 and a per-request seed.
[Published checkpoint](https://huggingface.co/ostris/Flex.1-alpha/tree/5dd0b1bc2a9421b891abcf7c9218993f696dd550)

## Inference

Build the shared C500 image and select the allocated render node. The first
run downloads the checkpoint. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/flex_1_alpha/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/flex.png
```

## Evaluation

The evaluator generates one image per prompt using the first 100 official
GenEval prompts and seeds 42 through 141. It reports the mean of the category
accuracies. The aligned ComfyUI run scored 0.7875 on both platforms.
[GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flex_1_alpha
```
