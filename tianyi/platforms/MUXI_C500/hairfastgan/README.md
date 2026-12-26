# HairFastGAN on MetaX C500

HairFastGAN transfers hairstyle shape and color to a face using two separate reference photos. The C500 runner uses the author's FP32 pipeline and the same checkpoints as A100. Its StyleGAN operations use native PyTorch on the C500. [HairFastGAN checkpoints](https://huggingface.co/AIRI-Institute/HairFastGAN/tree/47855f8ea72b02294649385211a1ae1fd7dcb58e)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. Save each request as one line in `requests.jsonl`, in face, hairstyle, and hair color order. [C500 setup](../whitebox_cartoonizer/README.md)

```json
{"image":["/assets/face.png","/assets/shape.png","/assets/color.png"],"seed":42,"output":"/outputs/edited.png"}
```

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/hairfastgan/run.sh \
  --requests /assets/requests.jsonl
```

Set `"aligned": true` for photos that have already gone through the author's FFHQ alignment.

## Evaluation

The Rapidata50 benchmark prepares 50 ordered triples from ten reference photos. ImgEdit Judge scored the archived C500 outputs **0.802** and the A100 outputs **0.832**. [Rapidata50 evaluation](../../../../evaluation/hairfast_rapidata/README.md)

```sh
python3 -m evaluation.hairfast_rapidata.evaluate_MUXIC500 --model hairfastgan
```
