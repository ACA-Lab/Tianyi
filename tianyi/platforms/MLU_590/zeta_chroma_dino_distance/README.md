# Zeta-Chroma Base DINO Distance on MLU590

This is the Chroma-based text-to-image checkpoint from the Zeta-Chroma DINO Distance release.

~~~sh
tianyi/platforms/MLU_590/zeta_chroma_dino_distance/run.sh \
  --prompt "a dog sitting beside a bicycle" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model zeta_chroma_dino_distance
~~~

GenEval scores 100 prompts and writes `geneval_metrics.json` under `outputs/<model>/geneval100-mlu590/`.
