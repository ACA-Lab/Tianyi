# Qwen Gaussian Splash on MLU590

Gaussian Splash Sharp uses a second photograph of the same scene to correct the first view's perspective and fill its blank areas. The PaintUnicorn run uses the author's 2509 perspective workflow with Qwen-Image-Lightning 8-step V1.1. The launcher downloads the fixed base and both LoRAs from Hugging Face. [Gaussian Splash](https://huggingface.co/dx8152/Qwen-Image-Edit-2511-Gaussian-Splash) · [Lightning](https://huggingface.co/lightx2v/Qwen-Image-Lightning)

Use the shared MLU590 image. [Build instructions](../../../../dockerfiles/README.md#mlu590-images)

Pass the damaged view first.

Example inputs · [kitchen-08.jpg](../../../models/qwen_gaussian_splash/kitchen-08.jpg) · [kitchen-00.jpg](../../../models/qwen_gaussian_splash/kitchen-00.jpg)

```bash
tianyi/platforms/MLU_590/qwen_gaussian_splash/run.sh \
  --image /workspace/tianyi/models/qwen_gaussian_splash/kitchen-08.jpg \
          /workspace/tianyi/models/qwen_gaussian_splash/kitchen-00.jpg \
  --prompt '高斯泼溅，参考图2的场景图，修复图1的场景图透视并修复空白区域。' \
  --output /outputs/repaired.png
```

The evaluation downloads two PaintUnicorn camera streams from Zenodo, prepares 50 paired views and scores each repair with the shared ImgEdit Judge. [PaintUnicorn protocol](../../../../evaluation/paintunicorn/README.md)

```bash
python3 evaluation/paintunicorn/evaluate_MLU590.py --model qwen_gaussian_splash
```
