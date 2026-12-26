# JoyAI Image Edit

The native Diffusers JoyImageEditPipeline reads the RGB source and edit instruction. The archived run used BF16 model CPU offload on one A100, 40 FlowMatch Euler steps, guidance 4.0 and a CUDA generator seeded for each image. The transformer, Qwen3-VL encoder and Wan VAE all come from the same checkpoint revision. [Model card and checkpoints](https://huggingface.co/jdopensource/JoyAI-Image-Edit-Diffusers/tree/4b41fb25d961f37668750178ccbb380da326201c)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/joyai_image_edit/run.sh \
  --image /workspace/tianyi/models/joyai_image_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model joyai_image_edit
```

Run `M000939-edit-146` scored all 50 ImgEdit images. The recorded Judge mean was **4.11/5 (0.822)**. Fifteen responses violated the rubric’s ordering constraint and retained their recorded scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
