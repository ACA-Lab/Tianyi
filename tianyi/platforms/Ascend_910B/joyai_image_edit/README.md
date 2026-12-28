# JoyAI Image Edit on Ascend 910B

The runner downloads [JoyAI Image Edit](https://huggingface.co/jdopensource/JoyAI-Image-Edit-Diffusers) and uses 40 steps with guidance 4.0. The seed sets the initial noise. The VAE samples separately, so repeated edits can vary.

```sh
tianyi/platforms/Ascend_910B/joyai_image_edit/run.sh --image /outputs/input.jpg \
  --prompt "Turn the photo into a watercolor." --seed 42 --output /outputs/edit.png
python3 -m evaluation.imgedit.evaluate_ascend910b --model joyai_image_edit
```

[ImgEdit Judge](https://huggingface.co/datasets/sysuyy/ImgEdit) scored the 50 edits **0.800** (A100 **0.822**).
