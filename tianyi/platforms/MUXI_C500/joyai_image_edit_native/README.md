# JoyAI-Image-Edit (native) on MetaX C500

[JoyAI-Image-Edit](https://huggingface.co/jdopensource/JoyAI-Image-Edit/tree/20af57b100ab1f71b73daab5e96d293d8bf8ab5f)
uses a text instruction to edit an input image. The [native pipeline](https://github.com/jd-opensource/JoyAI-Image/tree/0dc5673f3a124d8a064f06daecc4300a4eb76b98)
runs the transformer on one C500 and moves it to host memory after denoising
so the VAE can decode at full resolution on the card.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads the weights from Hugging Face.

Example input · [castle.jpg](../../../models/joyai_image_edit_native/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/joyai_image_edit_native/run.sh \
  --image /workspace/tianyi/models/joyai_image_edit_native/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/result.png
```

The model selects an aspect ratio from the 1024 base-size buckets. Both
platforms use BF16, 50 steps and guidance 4.0 with prompt rewriting disabled.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) runs the 50 fixed edits with seeds 42–91. The Judge
scored C500 **4.03/5 (0.806)** and A100 **4.21/5 (0.842)**.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model joyai_image_edit_native
```
