# LongCat-Image-Edit on MetaX C500

[LongCat-Image-Edit](https://huggingface.co/meituan-longcat/LongCat-Image-Edit) edits an RGB image from a written instruction. It can change an object or restyle the whole scene.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
Place a source photo in `outputs/input.jpg`. The first run downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/longcat_image_edit/run.sh \
  --image /outputs/input.jpg --prompt 'Replace the vase with a copper pitcher.' \
  --seed 42 --output /outputs/result.png
```

The BF16 pipeline uses model CPU offload, a CPU generator and an empty negative prompt.
The [shared sampling settings](../../../models/longcat_image_edit/config.json) specify 50 steps and guidance 4.5.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses the original 50 images and editing instructions. The judge scores each result against its source.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model longcat_image_edit
```
