# Qwen Gaussian Splash on Ascend 910B

Save the source and reference as `outputs/input.jpg` and `outputs/reference.jpg`. The runner downloads [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) with the [LoRA](https://huggingface.co/dx8152/Qwen-Image-Edit-2511-Gaussian-Splash) and [Lightning V1.1](https://huggingface.co/lightx2v/Qwen-Image-Lightning).

```bash
bash tianyi/platforms/Ascend_910B/qwen_gaussian_splash/run.sh --image /outputs/input.jpg /outputs/reference.jpg --prompt 'Repair the perspective of Figure 1 using Figure 2.' --output /outputs/edit.png
```

Score 50 [PaintUnicorn](../../../../evaluation/paintunicorn/) pairs with ImgEdit Judge.

```bash
python3 -m evaluation.paintunicorn.evaluate_ascend910b --model qwen_gaussian_splash
```
