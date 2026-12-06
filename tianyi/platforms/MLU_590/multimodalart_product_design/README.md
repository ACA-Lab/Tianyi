# FLUX Product Design on MLU590

Product Design is a FLUX.1-dev LoRA for rendering product concepts.

~~~sh
tianyi/platforms/MLU_590/multimodalart_product_design/run.sh \
  --prompt "A studio product photo of a modern kettle" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model multimodalart_product_design
~~~

The MLU GenEval recipe generates 1024 × 1024 images in 28 steps. Scores are saved under `outputs/multimodalart_product_design/geneval100-mlu590/`.
