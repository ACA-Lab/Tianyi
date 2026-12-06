# White-box Cartoonizer on MetaX C500

White-box Cartoonizer converts a source image into a cartoon. The A100 and C500 entries share image preprocessing and PNG output. A100 loads the TensorFlow SavedModel. C500 loads the adapted FP32 ONNX graph with explicit padding, converts it to MACA PyTorch and replaces two resize nodes with asymmetric interpolation. [Shared image code](../../../models/whitebox_cartoonizer/image.py) · [Original checkpoint](https://huggingface.co/sayakpaul/whitebox-cartoonizer/tree/c880046530255a7e07c2f430ef5948e869bb0dcf)

## Inference

Build the shared image on a MetaX host with `mx-model-adapter:3.5.3` available. The passing run used MACA 3.5.3.18 and driver 3.6.11.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
```

Place `whitebox_explicit_even_pad.onnx` in your asset directory. It is the file `conversion_env/whitebox_explicit_even_pad.onnx` in the `M001779-root-full-20261201` reproduction archive. The model checks its SHA-256 when loading. Set `MUXI_RENDER_DEVICE` to the render node of the allocated card. The launcher mounts that card into the container, where MACA PyTorch sees it as `cuda:0`, the first visible device.

```sh
export TIANYI_ASSET_DIR=/path/to/assets
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/whitebox_cartoonizer/run.sh \
  --image /assets/input.jpg --output /outputs/whitebox.png
```

The example reads `input.jpg` from the asset directory and writes `outputs/whitebox.png` in the repository. Set `TIANYI_OUTPUT_DIR` to write elsewhere. The model uses the image alone.

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model whitebox_cartoonizer
```

The runner uses the repository's fixed 50-image subset of ImgEdit single-turn, with the authors' Judge and the same three-dimension scoring protocol. The passing C500 run scored **0.394**, compared with **0.398** for A100 on the same subset. The benchmark fetches the pinned dataset and Judge into the Hugging Face cache. Use `--phase prepare`, `--phase generate`, or `--phase score` to run the stages separately. For local copies, pass `--benchmark-archive /assets/Benchmark.tar` and `--judge-dir /assets/ImgEdit_Judge`. [ImgEdit protocol and sample order](../../../../evaluation/imgedit/README.md)
