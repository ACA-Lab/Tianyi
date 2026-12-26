# Vishu the Cat on MLU590

[Vishu the Cat](https://huggingface.co/Apocalypse-19/Vishu-the-Cat)
is a DreamBooth fine-tune of Stable Diffusion 2.1 Base. Start the prompt
with `a photo of vishu cat` to draw the cat from the training photos.

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images)
from the repository root. The first run downloads the weights
from Hugging Face. The [A100 configuration](../../../models/vishu_the_cat/config.json)
sets 50 PNDM steps, guidance 7.5 and 512 × 512 output. A CPU generator
supplies the initial noise. The pipeline runs in FP16 on one MLU590.

```bash
bash tianyi/platforms/MLU_590/vishu_the_cat/run.sh \
    --prompt 'a photo of vishu cat by a window' --seed 42 --output /outputs/vishu_the_cat/cat.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
without adding the trigger phrase. Seeds run from 42 through 141. The CPU
detector counted 79 of 80 single-object and 9 of 20 two-object prompts
as correct, for a score of **0.71875**.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model vishu_the_cat
```
