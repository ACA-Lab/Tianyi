# Flex.2 Preview Inpaint on MetaX C500

[Flex.2-preview](https://huggingface.co/ostris/Flex.2-preview/tree/04512ad16ef6072afba83ec30fa2f1ea95cd5636) edits a masked region of an image from a text instruction.
The launcher runs [RMBG-2.0](https://huggingface.co/1038lab/RMBG-2.0) on the CPU to select the foreground for a single edit.
[BRIA RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0) uses the CC BY-NC 4.0 license.

The [A100 workflow](../../../models/flex2_preview_inpaint/workflow.json) uses 50 Euler steps at 1024 × 1024, the simple scheduler, guidance 3.5 and sampler CFG 1.
On C500 the last two VAE encoder GroupNorm layers compute statistics on the CPU in FP64 and round the mean and reciprocal standard deviation to BF16. The encoder inputs and outputs stay in BF16.

## Inference

Build the shared image from the repository root. Set `MUXI_RENDER_DEVICE` to the assigned card's render node.
The launcher downloads the checkpoint, [text encoders](https://huggingface.co/comfyanonymous/flux_text_encoders) and [VAE](https://modelscope.cn/models/AI-ModelScope/FLUX.1-dev) using the [A100 revisions](../../../models/flex2_preview_inpaint/config.json).

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/flex2_preview_inpaint/run.sh \
  --image /assets/input.jpg --prompt 'Transfer the image into a claymation style.' \
  --seed 42 --output /outputs/flex2_preview_inpaint/edited.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses the background mask for additions and background changes and the foreground mask for all other edits. The Judge compares each of the 50 outputs with the original image and instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flex2_preview_inpaint
```
