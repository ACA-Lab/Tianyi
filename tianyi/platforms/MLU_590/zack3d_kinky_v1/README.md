# Zack3D Kinky v1 on MLU590

[Zack3D Kinky v1](https://huggingface.co/Zack3D/Zack3D_Kinky-v1/tree/2f8d9ed817d1bdf30efbd6ee57206f408694d62e)
is a tag-based Stable Diffusion checkpoint trained on artwork from e621.
The example uses short tags to describe an animal and its surroundings.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/zack3d_kinky_v1/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/zack3d_kinky_v1/run.sh \
    --prompt 'safe, fox, forest, snowy ground, distant mountains' \
    --seed 42 --output /outputs/fox.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model zack3d_kinky_v1
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
