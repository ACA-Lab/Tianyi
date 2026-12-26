# DreamOmni2 7.6B GGUF on MetaX C500

[DreamOmni2](https://huggingface.co/rafacost/DreamOmni2-7.6B-GGUF) uses a
vision-language model to rewrite the edit instruction from the source image.
The F16 GGUF model runs on CPU. One C500 runs FLUX.1 Kontext in BF16 with
the edit LoRA at weight 1.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the GGUF files and LoRA from
Hugging Face and [Kontext](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev) from ModelScope.

Example input · [input.png](../../../models/dreamomni2_gguf/input.png)

```sh
bash tianyi/platforms/MUXI_C500/dreamomni2_gguf/run.sh \
  --image /workspace/tianyi/models/dreamomni2_gguf/input.png \
  --prompt 'Change the mug to light blue' \
  --seed 42 --output /outputs/edited.png
```

The [A100 configuration](../../../models/dreamomni2_gguf/config.json)
sets 30 steps and guidance 3.5. The output follows the resized image dimensions.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) runs both stages on 50 images
with seeds 42–91. The judge compares each edit with the source image and the
original instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model dreamomni2_gguf
```
