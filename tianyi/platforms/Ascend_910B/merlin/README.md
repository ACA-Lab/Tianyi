# Merlin on Ascend 910B

Compare a CT crop with text prompts. The runner downloads [Merlin](https://huggingface.co/stanfordmimi/Merlin) and the [Clinical-Longformer tokenizer](https://huggingface.co/yikuan8/Clinical-Longformer) from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/merlin/run.sh \
  --image /workspace/tianyi/models/merlin/synthetic-ct.nii.gz \
  --prompt "thoracic vertebrae" --output /outputs/merlin/similarities.json
```

The [VerSe19 evaluation](../../../../evaluation/verse19_merlin/) downloads the test scans and Genant grades. It scores 319 vertebrae using crop centers from the reference masks.

```bash
bash tianyi/platforms/Ascend_910B/merlin/run.sh --evaluate --work-dir /outputs/merlin-verse19
```
