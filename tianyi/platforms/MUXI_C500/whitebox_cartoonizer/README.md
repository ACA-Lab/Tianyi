# White-box Cartoonizer on MetaX C500

Cartoonize an image on MetaX C500 using the adapted ONNX model.

## Inference

On a MetaX host with `mx-model-adapter:3.5.3`, build the image from the repository root.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
```

In a Python 3.10 environment, export the published Hugging Face weights to ONNX.

```sh
pip install tensorflow-cpu==2.17.1 tf2onnx==1.16.1 onnx==1.17.0 huggingface-hub==0.35.1
python -m tianyi.platforms.MUXI_C500.whitebox_cartoonizer.prepare_model \
  /path/to/assets/whitebox_explicit_even_pad.onnx
```

Put `input.jpg` in the same directory.

```sh
export TIANYI_ASSET_DIR=/path/to/assets
export MUXI_RENDER_DEVICE=/dev/dri/renderD128  # Use your card's render node.
bash tianyi/platforms/MUXI_C500/whitebox_cartoonizer/run.sh \
  --image /assets/input.jpg --output /outputs/whitebox.png
```

The example writes `outputs/whitebox.png`.

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model whitebox_cartoonizer
```

See the [ImgEdit evaluation guide](../../../../evaluation/imgedit/README.md) for the sample set and scoring.
