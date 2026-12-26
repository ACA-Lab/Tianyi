# LongCat-Image-Edit on MetaX C500

[LongCat-Image-Edit](https://huggingface.co/meituan-longcat/LongCat-Image-Edit) edits an RGB image from a written instruction. It can change an object or restyle the whole scene.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads the weights from Hugging Face.

Example input · [castle.jpg](../../../models/longcat_image_edit/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/longcat_image_edit/run.sh \
  --image /workspace/tianyi/models/longcat_image_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/result.png
```

The BF16 pipeline uses model CPU offload, a CPU generator and an empty negative prompt.
The [shared sampling settings](../../../models/longcat_image_edit/config.json) specify 50 steps and guidance 4.5.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses the original 50 images and editing instructions. The judge scores each result against its source.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model longcat_image_edit
```
