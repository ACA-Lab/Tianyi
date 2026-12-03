# AsymFLUX.2 Klein 9B

The [AsymFLUX.2 adapter](https://huggingface.co/Lakonik/AsymFLUX.2-klein-9B) runs on the undistilled FLUX.2 Klein Base 9B with the author's pixel pipeline and Oklab color transform. The launcher downloads the base from ModelScope and the adapter from Hugging Face.

```bash
bash tianyi/models/asymflux2_klein_9b/run.sh --prompt "a photo of a bench" --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate --model asymflux2_klein_9b
```

The archived [GenEval100](../../../evaluation/geneval/) run generated 960×1280 images in BF16 with 38 steps and CFG 4. The detector marked 79/80 single-object images and 19/20 two-object images correct. Mean category accuracy was **0.96875**.
