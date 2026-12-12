# Protogen Nova on MLU590

[Protogen Nova](https://huggingface.co/darkstorm2150/Protogen_Nova_Official_Release/tree/e484d6a7e931a4bed3251145741a81948abd1331)
combines six earlier Protogen checkpoints for illustration and photorealistic images.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the pinned Diffusers components, including the original VAE, from Hugging Face.
The [A100 settings](../../../models/protogen_nova/config.json) specify 512 × 512 output,
25 PNDM steps and guidance 7.5. Inference runs in FP16 on MLU590.
The launcher uses Philox to approximate the initial CUDA noise for each seed.

```bash
bash tianyi/platforms/MLU_590/protogen_nova/run.sh \
    --prompt 'a photo of a stone bridge at sunset' \
    --seed 42 --output /outputs/protogen_nova.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model protogen_nova
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and
seeds 42–141. The CPU detector scores 80 single-object and 20 two-object images.
The final score averages the two category accuracies.
