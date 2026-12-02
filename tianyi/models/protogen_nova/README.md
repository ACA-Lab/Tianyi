# Protogen Nova

Generate a single image on an A100.

```sh
bash tianyi/models/protogen_nova/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/protogen_nova/bench.png
```

The archived run loaded the published Diffusers components, including the bundled VAE, in FP16. It used the PNDM scheduler, 25 steps, guidance scale 7.5 and a CUDA generator for 512 × 512 images. [Published model](https://huggingface.co/darkstorm2150/Protogen_Nova_Official_Release/tree/e484d6a7e931a4bed3251145741a81948abd1331) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model protogen_nova
```

The archived results give 77/80 correct single-object prompts and 11/20 correct two-object prompts. The mean of the two category accuracies is **0.75625**. [GenEval protocol](../../../evaluation/geneval/README.md)
