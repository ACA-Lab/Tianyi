# SD 1.5 Brightness ControlNet

The runner converts each original fixture to grayscale and passes it to the FP16 SD 1.5 ControlNet pipeline. The archived loader enabled xFormers 0.0.29.post2, model CPU offload and attention slicing in that order. Sampling uses 512 × 512 output, 20 UniPC steps, guidance 7.0, conditioning scale 1.0, an empty negative prompt and the fixture's CPU seed. [ControlNet revision](https://huggingface.co/latentcat/control_v1p_sd15_brightness/tree/8509361eb1ba89c03839040ed8c75e5f11bbd9c5) · [Base checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=1da7e88f8131250f694a8cbeaf0999d34c580318)

Example input · [luminance.png](luminance.png)

```sh
bash tianyi/models/sd15_brightness_controlnet/run.sh \
  --image /workspace/tianyi/models/sd15_brightness_controlnet/luminance.png \
  --prompt 'A wooden bench in the morning light.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model sd15_brightness_controlnet
```

Archived run `M001070-edit-02` generated and scored all 50 images. Its ImgEdit Judge mean was **2.09/5 (0.418)**. The 9 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
