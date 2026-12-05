# FHDR FLUX (M001030)

Accept the [checkpoint terms on Hugging Face](https://huggingface.co/kpsss34/FHDR_Uncensored) and export `HF_TOKEN`. The archived run used 512 × 512, 50 steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/fhdr_flux/run.sh --prompt 'a photo of a bench' --output /outputs/fhdr_flux.png
python3 evaluation/geneval/evaluate_MLU590.py --model fhdr_flux
```

Archived MLU590 GenEval100 score **0.88125**.
