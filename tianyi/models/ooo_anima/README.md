# OOO Anima

Run the [OOO Anima v10 checkpoint](https://huggingface.co/oron1208/OOO_Anima) with the original Anima text encoder and VAE. The launcher downloads all three files from Hugging Face. The model weights are subject to the license on the model card.

```bash
bash tianyi/models/ooo_anima/run.sh --prompt "a photo of a bench" --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate --model ooo_anima
```

The archived [GenEval100](../../../evaluation/geneval/) run used 1024×1024 images, 40 Euler ancestral steps with the simple schedule, and CFG 4.5. The detector marked 74/80 single-object images and 12/20 two-object images correct. Mean category accuracy was **0.7625**.
