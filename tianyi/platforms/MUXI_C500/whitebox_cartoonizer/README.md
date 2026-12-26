# White-box Cartoonizer on MetaX C500

White-box Cartoonizer turns a photo into a cartoon. On C500 it uses the same published TensorFlow SavedModel as on A100. [Model weights](https://huggingface.co/sayakpaul/whitebox-cartoonizer/tree/c880046530255a7e07c2f430ef5948e869bb0dcf)

## Inference

Build the shared image from the repository root on a MetaX host with Docker Buildx and `mx-model-adapter:3.5.3`.

```sh
docker buildx build --builder default --load \
  -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
```

[Select your assigned GPU](../README.md#setup).
The first run downloads the SavedModel from Hugging Face.

Example input · [castle.jpg](../../../models/whitebox_cartoonizer/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/whitebox_cartoonizer/run.sh \
  --image /workspace/tianyi/models/whitebox_cartoonizer/castle.jpg \
  --output /outputs/whitebox.png
```

The example writes `whitebox.png` in `TIANYI_OUTPUT_DIR`, which defaults to `outputs/`.

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model whitebox_cartoonizer
```

See the [ImgEdit evaluation guide](../../../../evaluation/imgedit/README.md) for the sample set and scoring.
The C500 SavedModel run scored **0.398** on the 50-image subset.
