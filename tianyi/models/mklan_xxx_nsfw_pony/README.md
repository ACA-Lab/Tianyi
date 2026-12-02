# MKLAN XXX NSFW Pony

Generate a prompt on one A100.

```sh
bash tianyi/models/mklan_xxx_nsfw_pony/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/mklan_xxx_nsfw_pony/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/stablediffusionapi/mklan-xxx-nsfw-pony/tree/ab867c7f18d7423e25b93253312dd7e701857291) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model mklan_xxx_nsfw_pony
```

The archived detector recorded 80/80 for single objects and 14/20 for two objects. The mean category accuracy is **0.85**. [GenEval protocol](../../../evaluation/geneval/README.md)
