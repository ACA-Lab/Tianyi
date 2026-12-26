# Blue Pencil v9b on MLU590

[Blue Pencil v9b](https://huggingface.co/bluepen5805/blue_pencil/tree/2fb9a3946079ef6136339144315a8b210e42db88) is an SD 1.5 checkpoint for illustrations. The [A100 settings](../../../models/blue_pencil_v9b/config.json) use 20 DDIM steps, guidance 7.5 and eta 0 at 512 × 512.

## Inference

Run from the repository root in the shared MLU590 image. Diffusers 0.30.3 loads the FP16 checkpoint with the SD 1.5 YAML and a separate CLIP text encoder. All three come from Hugging Face. The runner prepares the initial latents with the [shared A100 tables](../chronoedit_14b/README.md#inference).

```sh
bash tianyi/platforms/MLU_590/blue_pencil_v9b/run.sh \
    --prompt 'a seaside town in summer' --seed 42 --output /outputs/blue_pencil_v9b/town.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141. The CPU detector returned identical verdicts on all 100 pairs. Both platforms scored **0.71875**.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model blue_pencil_v9b
```
