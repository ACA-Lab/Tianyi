# Protogen Infinity on MLU590

[Protogen Infinity](https://huggingface.co/darkstorm2150/Protogen_Infinity_Official_Release/tree/1b82f8760aa3478f30d1845d2a0c1c554f158e75)
is a Stable Diffusion checkpoint for text-to-image generation. The pipeline
uses the VAE bundled with the model.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/protogen_infinity/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/protogen_infinity/run.sh \
    --prompt 'a stone bridge over a stream in a pine forest, soft morning light' \
    --seed 42 --output /outputs/bridge.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model protogen_infinity
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
