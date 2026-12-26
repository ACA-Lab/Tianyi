# Shakker FilmPortrait on MetaX C500

[FilmPortrait](https://huggingface.co/Shakker-Labs/FilmPortrait) is a
FLUX.1-dev LoRA for portraits with film grain and the colors of reversal
film. The runner appends `filmfotos, film grain, reversal film photography`
to the prompt and fuses the adapter at 0.9.

## Inference

Follow the [C500 setup](../README.md#setup). The runner downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and FilmPortrait from Hugging Face. It generates a
768 × 1024 image in BF16 with 24 steps and guidance 3.5.

```sh
bash tianyi/platforms/MUXI_C500/shakker_film_portrait/run.sh \
  --prompt 'a portrait of a potter in a sunlit studio' --seed 42 --output /outputs/portrait.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#shakker-filmportrait-on-c500)
uses the first 100 prompts and CPU seeds 42–141. The overall score is
the mean of the single-object and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_film_portrait
```
