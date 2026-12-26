# FLUX.2 Klein Smart Character Swap on MLU590

The Smart Character Swap adapter transfers the identity from a reference face to a separate target photo. The runner uses FLUX.2 Klein Base 9B in BF16 with adapter weight 0.85 and model CPU offload to one MLU590. It generates a 512 × 768 image in 20 steps with guidance 3. [Adapter](https://huggingface.co/nhathoangfoto/Flux.2-Klein-9B-SmartCharacterSwap/tree/459fb03450f1759b3908461d2be7805db83e95a3) · [Base](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3)

## Inference

Run from the repository root. Accept access to the base model on Hugging Face and set `HF_TOKEN` before the first download.

Example inputs · [avatar.png](../../../models/klein_smart_character_swap/avatar.png) · [mannequin.png](../../../models/klein_smart_character_swap/mannequin.png)

```sh
bash tianyi/platforms/MLU_590/klein_smart_character_swap/run.sh \
  --image /workspace/tianyi/models/klein_smart_character_swap/avatar.png \
          /workspace/tianyi/models/klein_smart_character_swap/mannequin.png \
  --prompt 'Replace the face in the second image with the face from the first image.' \
  --seed 42 --output /outputs/swap.png
```

## Evaluation

The evaluator prepares 50 face and scene pairs from the pinned Rapidata release. The ImgEdit Judge scores the two references and each generated result on MLU590. The archived run scored **3.24/5 (0.648)**. [Dataset, photo credits and scoring](../../../../evaluation/rapidata_swap/README.md)

```sh
python3 evaluation/rapidata_swap/evaluate_MLU590.py --model klein_smart_character_swap
```

The run writes generated images, photo attributions, Judge responses and `metrics.json` under `outputs/klein_smart_character_swap/rapidata_swap50-mlu590/`.
