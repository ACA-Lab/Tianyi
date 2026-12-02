# Protogen x5.3

Generate a single image on an A100.

```sh
bash tianyi/models/protogen_x5_3/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/protogen_x5_3/bench.png
```

The archived run loaded the published Diffusers components, including the bundled VAE, in FP16. It used the PNDM scheduler, 25 steps, guidance scale 7.5 and a CUDA generator for 512 × 512 images. [Published model](https://huggingface.co/darkstorm2150/Protogen_x5.3_Official_Release/tree/9c70c6edf4ed07460b9d6859d42340c3b9c22a83) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model protogen_x5_3
```

The archived results give 78/80 correct single-object prompts and 10/20 correct two-object prompts. The mean of the two category accuracies is **0.7375**. [GenEval protocol](../../../evaluation/geneval/README.md)
