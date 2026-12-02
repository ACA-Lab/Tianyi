# JoyAI Image Edit

```sh
python3 evaluation/imgedit/evaluate.py --model joyai_image_edit
```

The native Diffusers JoyImageEditPipeline reads the RGB source and edit instruction. The archived run used BF16 model CPU offload on one A100, 40 FlowMatch Euler steps, guidance 4.0 and a CUDA generator seeded for each image. The transformer, Qwen3-VL encoder and Wan VAE all come from the same checkpoint revision. [Model card and checkpoints](https://huggingface.co/jdopensource/JoyAI-Image-Edit-Diffusers/tree/4b41fb25d961f37668750178ccbb380da326201c)

Run `M000939-edit-146` scored all 50 ImgEdit images. The recorded Judge mean was **4.11/5 (0.822)**. Fifteen responses violated the rubric’s ordering constraint and retained their recorded scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
