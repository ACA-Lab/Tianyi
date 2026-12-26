# Qwen Gaussian Splash

The Sharp adapter repairs the perspective and black margins of one view using a second synchronized photograph. Each input is fitted inside 768 × 512 with Lanczos. The recorded CUDA pipeline uses the Qwen-Image-Edit-2509 base, the Gaussian Splash Sharp adapter and Qwen-Image-Lightning 8-step V1.1. Both adapter weights are 1.0. The author’s repository name includes 2511. The scored run loaded ModelScope 2509 revision `bf4d49e4351c996412ba6dbe39e0af68b836684b`. Its 33 pipeline files match the public Hugging Face snapshot used by the shared loader. [Author checkpoint](https://huggingface.co/dx8152/Qwen-Image-Edit-2511-Gaussian-Splash/tree/b9437a9942c430dd835ad50f33588e4c7f95fcdf) · [Scored base](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e)

Example inputs · [kitchen-08.jpg](kitchen-08.jpg) · [kitchen-00.jpg](kitchen-00.jpg)

```sh
bash tianyi/models/qwen_gaussian_splash/run.sh \
  --image /workspace/tianyi/models/qwen_gaussian_splash/kitchen-08.jpg \
          /workspace/tianyi/models/qwen_gaussian_splash/kitchen-00.jpg \
  --prompt '高斯泼溅，参考图2的场景图，修复图1的场景图透视并修复空白区域。' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```bash
python3 -m evaluation.paintunicorn.evaluate --model qwen_gaussian_splash
```

M000555 completed 50/50 perspective repairs in `M000555-edit-04`. The recorded mean was **4.91/5**, or **0.982**, with zero score-order violations. Each generated image measured 768 × 512. [Inputs and scoring](../../../evaluation/paintunicorn/README.md)
