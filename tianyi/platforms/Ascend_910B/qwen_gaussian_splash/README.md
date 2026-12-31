# Qwen Gaussian Splash on Ascend 910B

Save the damaged view as `outputs/input.jpg` and a second view of the same scene as `outputs/reference.jpg`. The runner downloads [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509), [Gaussian Splash](https://huggingface.co/dx8152/Qwen-Image-Edit-2511-Gaussian-Splash) and [Lightning V1.1](https://huggingface.co/lightx2v/Qwen-Image-Lightning).

```bash
bash tianyi/platforms/Ascend_910B/qwen_gaussian_splash/run.sh --image /outputs/input.jpg /outputs/reference.jpg --prompt 'Repair the perspective of Figure 1 using Figure 2.' --output /outputs/edit.png
```

On 50 [PaintUnicorn](https://doi.org/10.5281/zenodo.16317040) pairs, the normalized [ImgEdit Judge](https://huggingface.co/datasets/sysuyy/ImgEdit) score was **0.984** on 910B and **0.982** on A100.

```bash
python3 -m evaluation.paintunicorn.evaluate_ascend910b --model qwen_gaussian_splash
```
