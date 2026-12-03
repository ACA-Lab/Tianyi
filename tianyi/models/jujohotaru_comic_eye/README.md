# JujoHotaru Comic 1 eye LoRA

Apply [Comic 1 Type 1](https://huggingface.co/JujoHotaru/lora/tree/43dc6309b7d79357b80f72c37a38f7be6d557415) to the [SD 1.5 Diffusers base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=dc983240dd78d8251f6bbad75fd837e54006b3cc). The A100 run uses LoRA weight 1.0, 50 PNDM steps, CFG 7.5 and 512 × 512 images.

```sh
bash tianyi/models/jujohotaru_comic_eye/run.sh --prompt 'anime portrait with comic >_< eyes' --seed 42 --output /outputs/comic.png
python3 evaluation/geneval/evaluate.py --model jujohotaru_comic_eye
```

The [GenEval100 evaluation](../../../evaluation/geneval/) scored **0.6375**: 78/80 single-object prompts and 6/20 two-object prompts.
