# ZB-Tech Text-to-Image

The reported A100 run used the repository's LoRA with the FP16 Stable Diffusion XL base. Its 512 × 512 images used PNDM, 50 steps, guidance 7.5 and CPU-seeded noise. [Adapter](https://huggingface.co/ZB-Tech/Text-to-Image/tree/7f21e47c14713a2e518cebb03de7601fe89a88f4) · [Base checkpoint](https://modelscope.cn/models/stabilityai/stable-diffusion-xl-base-1.0)

```sh
bash tianyi/models/zb_tech_text_to_image/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/zb_tech_text_to_image/bench.png
python3 evaluation/geneval/evaluate.py --model zb_tech_text_to_image
```

GenEval accepted 72 of 80 single-object images and 8 of 20 two-object images. The category mean was **0.65**. [Evaluation](../../../evaluation/geneval)
