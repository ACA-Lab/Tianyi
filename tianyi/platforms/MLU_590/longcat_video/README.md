# LongCat-Video on MLU590

LongCat-Video generates 480p clips from text on one MLU590.

~~~sh
tianyi/platforms/MLU_590/longcat_video/run.sh \
  --prompt "A dog runs through a field" --seed 42 --output /outputs/sample.mp4
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model longcat_video
~~~

The evaluator runs the 15-prompt VBench text-to-video subset.
