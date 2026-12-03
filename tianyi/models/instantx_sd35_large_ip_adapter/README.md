# InstantX SD3.5 Large IP-Adapter

Run the [InstantX adapter](https://huggingface.co/InstantX/SD3.5-Large-IP-Adapter) with SD3.5 Large and the SigLIP image encoder. The launcher uses the same publisher reference image for each prompt, as in the archived run.

```bash
bash tianyi/models/instantx_sd35_large_ip_adapter/run.sh --prompt "a photo of a bench" --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate --model instantx_sd35_large_ip_adapter
```

The archived [GenEval100](../../../evaluation/geneval/) run used 768×768 images, 24 steps, guidance 5, and adapter scale 0.5. The detector marked 72/80 single-object images and 11/20 two-object images correct. Mean category accuracy was **0.725**. This measures text adherence with the fixed reference.
