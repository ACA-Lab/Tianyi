# CenKreChro SVDQ

The [CenKreChro V2.3 INT4 checkpoint](https://huggingface.co/spooknik/CenKreChro-SVDQ) runs with Nunchaku on one A100. The launcher downloads the quantized transformer and the original FLUX.1-dev text encoders and VAE.

```bash
bash tianyi/models/cenkrechro_svdq/run.sh --prompt "a photo of a bench" --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate --model cenkrechro_svdq
```

The archived [GenEval100](../../../evaluation/geneval/) run used 1024×1024 images, 28 steps, and guidance 3.5. The detector marked 78/80 single-object images and 20/20 two-object images correct. Mean category accuracy was **0.9875**.
