# JoyAI Image Edit on MetaX C500

[JoyAI Image Edit](https://huggingface.co/jdopensource/JoyAI-Image-Edit-Diffusers) edits a source image from a text instruction. The pipeline takes the original RGB image and chooses the output size. Both platforms use BF16, model CPU offload and [40 steps with guidance 4](../../../models/joyai_image_edit/config.json).

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the weights from Hugging Face.

Example input · [castle.jpg](../../../models/joyai_image_edit/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/joyai_image_edit/run.sh \
  --image /workspace/tianyi/models/joyai_image_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/joyai_edit.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) scores 50 edits against the source images and instructions. Both platforms use device generators with seeds 42–91.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model joyai_image_edit
```
