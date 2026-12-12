# Replicant v2.0 on MLU590

[Replicant v2.0](https://huggingface.co/gsdf/Replicant-V2.0/tree/b307098c41be34b3bc027b3c867b85da8b76c10a) generates illustrations and photos from text. The launcher downloads the same checkpoint and [SD 2.1 configuration](../../../models/replicant_v2_0/config.json) as A100. The text encoder runs in FP16 on CPU. The MLU590 denoises in FP16 and decodes with the FP32 VAE.

## Inference

```sh
bash tianyi/platforms/MLU_590/replicant_v2_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/replicant_v2_0.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/) uses the first pass of the author's portrait example at 640 × 960 with 25 DPM++ 2M Karras steps, guidance 10 and CPU seeds 42–141. GenEval scores the images on CPU.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model replicant_v2_0
```

On both A100 and MLU590, the detector accepted 80/80 single-object images and 13/20 two-object images. The mean category accuracy was **0.825**.
