# Color-Canny ControlNet on Ascend 910B

[Color-Canny](https://huggingface.co/ghoskno/Color-Canny-Controlnet-model) darkens Canny edges and keeps the reference colors. The runner downloads [SD 1.5](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) and the ControlNet weights.

```bash
bash tianyi/platforms/Ascend_910B/color_canny_controlnet/run.sh --image /workspace/tianyi/models/color_canny_controlnet/bench.jpg --prompt 'a photo of a bench' --seed 42 --output /outputs/color_canny_controlnet/bench.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) with matched [COCO val2014](https://cocodataset.org/#download) photos. Seven prompts use crops from two photos.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model color_canny_controlnet
```
