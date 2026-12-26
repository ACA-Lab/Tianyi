# Qwen Gaussian Splash on MetaX C500

The Sharp adapter repairs a damaged view of a scene using a second photograph. The shared A100 preset uses Qwen-Image-Edit-2509 with the Sharp and eight-step Lightning adapters, both at strength 1. It fits both input images inside 768 × 512 and generates a 768 × 512 image with BF16 weights. [Sharp adapter](https://huggingface.co/dx8152/Qwen-Image-Edit-2511-Gaussian-Splash/tree/b9437a9942c430dd835ad50f33588e4c7f95fcdf) · [Base checkpoint](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`. Pass the damaged image first and the reference image second.

Example inputs · [kitchen-08.jpg](../../../models/qwen_gaussian_splash/kitchen-08.jpg) · [kitchen-00.jpg](../../../models/qwen_gaussian_splash/kitchen-00.jpg)

~~~sh
tianyi/platforms/MUXI_C500/qwen_gaussian_splash/run.sh \
  --image /workspace/tianyi/models/qwen_gaussian_splash/kitchen-08.jpg \
          /workspace/tianyi/models/qwen_gaussian_splash/kitchen-00.jpg \
  --prompt '高斯泼溅，参考图2的场景图，修复图1的场景图透视并修复空白区域。' \
  --seed 42 --output /outputs/restored.png
~~~

The [PaintUnicorn evaluation](../../../../evaluation/paintunicorn/README.md) uses the same 50 synchronized camera pairs, prompts and seeds as the A100 evaluation.

~~~sh
python3 -m evaluation.paintunicorn.evaluate_MUXIC500 --model qwen_gaussian_splash
~~~
