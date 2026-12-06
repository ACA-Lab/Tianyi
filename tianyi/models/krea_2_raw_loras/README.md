# Krea 2 Raw LoRA

The A100 route uses DiffSynth's Krea 2 pipeline and the [A_J_Lee portrait LoRA](https://huggingface.co/pmczip/Krea2Raw_Loras/tree/0e73d35136ff876ab5a994a847a871d23c2a8a48). The portrait trigger is `4j133`.

```bash
bash tianyi/models/krea_2_raw_loras/run.sh --prompt '4j133, a portrait in natural light' --seed 42 --output /outputs/krea_2_raw_loras/portrait.png
```

The 100-prompt evaluation scored 0.925 on one A100 (M001559-t2i-07).

```bash
python3 evaluation/geneval/evaluate.py --model krea_2_raw_loras
```
