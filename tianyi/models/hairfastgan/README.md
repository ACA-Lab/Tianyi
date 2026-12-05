# HairFastGAN

Transfer hair shape and color to a face with the author's HairFast pipeline. The launcher downloads the pinned [HairFastGAN checkpoints](https://huggingface.co/AIRI-Institute/HairFastGAN/tree/47855f8ea72b02294649385211a1ae1fd7dcb58e). OpenAI CLIP and the original ResNet initialize from their author URLs.

List the face, hairstyle and color references in that order in a JSONL request.

```json
{"image":["/outputs/face.png","/outputs/shape.png","/outputs/color.png"],"seed":42,"output":"/outputs/edited.png"}
```

```bash
GPU_ID=0 tianyi/models/hairfastgan/run.sh --requests /outputs/requests.jsonl
```

Set `"aligned": true` for inputs already aligned with the author's FFHQ preprocessing. See the [50-triple evaluation](../../../evaluation/hairfast_rapidata/).
