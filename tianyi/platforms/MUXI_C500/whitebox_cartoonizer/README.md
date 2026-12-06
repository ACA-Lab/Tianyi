# White-box Cartoonizer on MetaX C500

White-box Cartoonizer converts a source image into a cartoon. C500 imports image preprocessing and PNG output from the A100 inference module. It loads the adapted FP32 ONNX graph with explicit padding, converts it to MACA PyTorch and replaces two resize nodes with asymmetric interpolation. [A100 inference](../../../models/whitebox_cartoonizer/infer.py) · [Original checkpoint](https://huggingface.co/sayakpaul/whitebox-cartoonizer/tree/c880046530255a7e07c2f430ef5948e869bb0dcf)

## Inference

Build the shared image on a MetaX host with `mx-model-adapter:3.5.3` available. The passing run used MACA 3.5.3.18 and driver 3.6.11.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
```

Extract `conversion_env/whitebox_explicit_even_pad.onnx` from the `M001779-root-full-20261201` reproduction archive into your asset directory. Its SHA-256 is `f4394ece9ec2af627f9f19bf45f77f0408154d62e315a6c4787e6fb6f4534609`. Set `MUXI_RENDER_DEVICE` to the allocated card's render node. MACA PyTorch sees the mounted card as `cuda:0`.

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

The runner uses the repository's fixed 50-image subset of ImgEdit single-turn and the authors' three-dimension Judge. The passing C500 run scored **0.394**, compared with **0.398** for A100. Use `--phase prepare`, `--phase generate`, or `--phase score` to run a single stage. To score with a local copy of the pinned Judge, pass `--judge-dir /assets/ImgEdit_Judge`. [ImgEdit protocol and sample order](../../../../evaluation/imgedit/README.md)
