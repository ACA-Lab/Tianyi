# FHDR FLUX on Ascend 910B

Accept the [FHDR checkpoint terms](https://huggingface.co/kpsss34/FHDR_Uncensored) and sign in to Hugging Face. The runner uses the [A100 settings](../../../models/fhdr_flux/config.json) for 40 steps at 1024 × 1024.

```bash
bash tianyi/platforms/Ascend_910B/fhdr_flux/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/fhdr_flux/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model fhdr_flux
```
