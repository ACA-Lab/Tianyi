# FLUX.1 Fill Dev on MetaX C500

FLUX.1 Fill Dev edits the masked region of an image using a text instruction. The C500 launcher uses the same full-frame white RGB mask and [sampling settings](../../../models/flux1_fill_dev/config.json) as the A100 launcher. It computes the pooled CLIP embedding on CPU and runs 50 steps on C500 at 1232 × 1632 with guidance 30. [Model weights](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev/tree/358293da0354175698b67ec8299acf928313a78a)

## Inference

Follow the [C500 setup](../README.md#setup) to build the image and select your card. Accept the model terms on Hugging Face and use a token with access to the model.

Example input · [castle.jpg](../../../models/flux1_fill_dev/castle.jpg)

```sh
export HF_TOKEN='your-token'
bash tianyi/platforms/MUXI_C500/flux1_fill_dev/run.sh \
  --image /workspace/tianyi/models/flux1_fill_dev/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model flux1_fill_dev
```

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) evaluates 50 edits against their source images and instructions. The accepted C500 score was **0.492**.
