# How2Draw LoRA on MetaX C500

[How2Draw](https://huggingface.co/glif/how2draw/tree/485c751ecf99e3f04e69b58d363f2c3bb9a76fa4)
adapts [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
to illustrate how to draw a subject in stages. The C500 uses the
[A100 settings](../../../models/glif_how2draw/config.json) for 1024 × 1024
images, with 28 FlowMatch Euler steps, guidance 3.5 and a CPU generator.
The pipeline runs in FP16 and decodes images with an FP32 VAE.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the assigned card's render node. The first
run downloads FLUX.1-dev from ModelScope and the LoRA from Hugging Face.
Add `How2Draw` to your prompt to get the drawing tutorial style.

```sh
bash tianyi/platforms/MUXI_C500/glif_how2draw/run.sh \
  --prompt 'a dolphin, How2Draw' --seed 42 --output /outputs/glif_how2draw/dolphin.png
```

## Evaluation

Both platforms use the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
unchanged, with seeds 42–141. The CPU evaluator reports the mean of the
single-object and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model glif_how2draw
```
