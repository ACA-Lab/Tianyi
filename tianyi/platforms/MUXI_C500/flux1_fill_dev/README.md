# FLUX.1 Fill Dev on MetaX C500

FLUX.1 Fill Dev edits the masked region of an image using a text instruction. This launcher supplies a full-frame white mask, computes the CLIP pooled embedding on CPU and generates on C500 at 1232 × 1632. [Model weights](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev/tree/358293da0354175698b67ec8299acf928313a78a)

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md). Accept the model terms on Hugging Face and use a token with access to the model. Put `input.jpg` in your input directory.

```sh
export HF_TOKEN='your-token'
export MUXI_RENDER_DEVICE=/dev/dri/renderD128  # Use your card's render node.
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/flux1_fill_dev/run.sh \
  --image /assets/input.jpg --prompt "Add a cat sitting near the door" \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model flux1_fill_dev
```

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) evaluates 50 edits against their source images and instructions. The accepted C500 score was **0.492**.
