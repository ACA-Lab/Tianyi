# LTX-2.3 Googly Eyes on Ascend 910B

The [LoRA](https://huggingface.co/TheBurgstall/ltx-2.3-googlyeyes-lora) takes a 17-frame zoom clip made from the input image. The runner downloads [LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3) and [Gemma 3](https://huggingface.co/Comfy-Org/ltx-2) and renders 576 × 320 video at 24 fps.

```sh
bash tianyi/platforms/Ascend_910B/ltx23_googlyeyes/run.sh --image /workspace/tianyi/models/ltx23_googlyeyes/bear.jpg --prompt 'a bear in the water' --seed 42 --output /outputs/ltx23_googlyeyes.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) uses the same zoom for all 15 images.

```sh
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model ltx23_googlyeyes
```
