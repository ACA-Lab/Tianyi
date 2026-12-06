# LongCat-Image-Dev on MLU590

LongCat-Image-Dev is the development text-to-image checkpoint in the LongCat family.

~~~sh
tianyi/platforms/MLU_590/longcat_image_dev/run.sh \
  --prompt "a bicycle leaning against a wall" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model longcat_image_dev
~~~

GenEval scores 100 prompts and writes `geneval_metrics.json` under `outputs/<model>/geneval100-mlu590/`.
