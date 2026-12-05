# Kiwi-Edit LOVEU subset

```sh
python3 -m evaluation.kiwi_loveu.evaluate
```

The evaluator downloads the official LOVEU archive and uses the frozen 15 videos, target captions, and seeds 42–56. PickScore averages the image-text scores across all decoded frames of each clip and then gives every clip equal weight. It also reports the mean CLIP image-text logit and the mean off-diagonal frame embedding cosine in `scores.json`.

The published scorer uses the CUDA 12.4 image's PyTorch 2.6 runtime to load the pinned PickScore checkpoint. The archived evaluation used PyTorch 2.5.1. [LOVEU-TGVE 2023](https://github.com/showlab/loveu-tgve-2023/tree/d75589f29fc240df9b6ea36d6143913300a5ccfa)
