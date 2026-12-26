# 2.5D Toonimies on MLU590

2.5D Toonimies is a Stable Diffusion 1.5 checkpoint for stylized illustrations. It supplies its own CLIP encoder, UNet and VAE. The MLU590 runner uses FP16 inference with FP32 VAE decoding, 50 PNDM steps and a guidance scale of 7.5 for 512 × 512 images. [Checkpoint](https://huggingface.co/Konichan/Archive-Models/blob/92508b35a49ad8c8e10f4d6ab192fab01a5db320/multi/2.5D%20Toonimies.safetensors) · [ModelScope configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/tree/dc983240dd78d8251f6bbad75fd837e54006b3cc)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the checkpoint and the SD1.5 pipeline configuration.

```sh
bash tianyi/platforms/MLU_590/toonimies_2_5d/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/toonimies_2_5d/bench.png
```

## Evaluation

GenEval generates 100 images on MLU590 and scores them on CPU. The archived run scored **0.60**, with 64/80 single-object and 8/20 two-object prompts correct.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model toonimies_2_5d
```
