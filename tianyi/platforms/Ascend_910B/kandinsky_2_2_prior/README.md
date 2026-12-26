# Kandinsky 2.2 Prior on Ascend 910B

The [prior](https://huggingface.co/kandinsky-community/kandinsky-2-2-prior) runs for 50 steps and the [decoder](https://huggingface.co/kandinsky-community/kandinsky-2-2-decoder) for 100.

```bash
bash tianyi/platforms/Ascend_910B/kandinsky_2_2_prior/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/kandinsky_2_2_prior/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model kandinsky_2_2_prior
```
