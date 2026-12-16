# Haru no Sumi on MLU590

[Haru no Sumi](https://huggingface.co/DeltaAtlas/Haru_no_Sumi/tree/66dceeb97e5cbc42ddd602048857c780ae546118) is an SD 1.5 checkpoint for ink illustrations. It uses the checkpoint’s VAE and a separate CLIP text encoder. The first run downloads the files pinned in the [A100 configuration](../../../models/haru_no_sumi/config.json) from Hugging Face.

## Inference

Run from the repository root with the shared MLU590 image and [A100 noise tables](../chronoedit_14b/README.md#inference). Both platforms use FP16, 20 PNDM steps and guidance 7.5 at 512 × 512. The MLU UNet rounds convolution outputs to FP16 before adding the bias.

```sh
bash tianyi/platforms/MLU_590/haru_no_sumi/run.sh \
    --prompt 'a crane among reeds, ink on paper' --seed 42 --output /outputs/haru_no_sumi/crane.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model haru_no_sumi
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts and seeds 42–141. The CPU detector marked 10/80 single-object and 0/20 two-object images correct on each platform, for a score of **0.0625**.
