# Chroma Unlocked v50 Q8_0

Run the [Chroma GGUF checkpoint](https://huggingface.co/silveroxides/Chroma-GGUF) with the Chroma T5 encoder and VAE used in the archived workflow.

```bash
bash tianyi/models/chroma_unlocked_v50_q8_0/run.sh --prompt "a photo of a bench" --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate --model chroma_unlocked_v50_q8_0
```

The [GenEval100](../../../evaluation/geneval/) run used 512×512 images, 50 DPM++ 2M steps, the simple scheduler, and CFG 7.5. The detector marked 77/80 single-object images and 16/20 two-object images correct. Mean category accuracy was **0.88125**.
