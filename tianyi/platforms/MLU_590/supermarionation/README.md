# Supermarionation on MLU590

[Supermarionation](https://huggingface.co/tuwonga/supermarionation/tree/316faa0805a4bbb9fd6fc4c7a6e00d0cbd21aa13)
is a fine-tune for miniature scenes, puppets and vehicles. Describe
the subject followed by `in supermarionation style`.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/supermarionation/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/supermarionation/run.sh \
    --prompt 'a miniature orange rescue helicopter in supermarionation style' \
    --seed 42 --output /outputs/helicopter.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model supermarionation
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
