# HDM XUT 340M Anime

Run the [HDM XUT anime checkpoint](https://huggingface.co/KBlueLeaf/HDM-xut-340M-anime) with its native eager sampler. The launcher downloads the model's transformer, Qwen text encoder, and VAE.

```bash
bash tianyi/models/hdm_xut_340m_anime/run.sh --prompt "a photo of a bench" --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate --model hdm_xut_340m_anime
```

The archived [GenEval100](../../../evaluation/geneval/) run used 512×512 images, 50 steps, guidance 7.5, and an empty negative prompt. The detector marked 2/80 single-object images and 0/20 two-object images correct. Mean category accuracy was **0.0125**.
