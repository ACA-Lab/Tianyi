# JujoHotaru Comic 1 Eye LoRA on Ascend 910B

The runner applies the [Comic 1 eye LoRA](https://huggingface.co/JujoHotaru/lora) to [SD 1.5](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) and decodes the image in FP32.

```bash
bash tianyi/platforms/Ascend_910B/jujohotaru_comic_eye/run.sh --prompt "A comic portrait with bright blue eyes" --output /outputs/image.png
```

Evaluate the first 100 [GenEval](../../../../evaluation/geneval/) prompts.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model jujohotaru_comic_eye
```
