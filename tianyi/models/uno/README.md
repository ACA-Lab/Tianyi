# UNO

UNO uses the rank-512 adapter on FLUX.1-dev with CPU offload on one A100. The evaluated setting uses a reference resized to a 512-pixel long side, 512 × 512 outputs, 25 steps and guidance 4. [Adapter](https://huggingface.co/bytedance-research/UNO/tree/cd4a5a8896243db22aaf4a2d3d2a9511c437fb12) · [Author code](https://github.com/bytedance/UNO/tree/a563432dcfb4caf98df4368facb8102bf97d376c)

Example input · [bench.jpg](bench.jpg)

```sh
bash tianyi/models/uno/run.sh --image /workspace/tianyi/models/uno/bench.jpg --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The GenEval100 run used class-matched COCO val2014 references, including seven two-object composites. It accepted 34/80 single-object and 1/20 two-object images for a GenEval100 score of **0.2375**. [Reference mapping](../../../evaluation/geneval/uno_coco_references.jsonl) · [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model uno
```
