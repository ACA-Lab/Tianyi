# AnimaYume v0.2 on MetaX C500

AnimaYume v0.2 generates anime-style images from text. Both platforms
use the native Anima loader and generate 512 × 512 images with 25
ER-SDE steps on the simple schedule, guidance 4 and a CPU seed.
[Model, text encoder and VAE](https://huggingface.co/duongve/AnimaYume/tree/b47fb651c5bc258e55795531a9d61daf90311f58)

Run from the repository root with the shared C500 image. The first run
downloads the three pinned files.

```sh
bash tianyi/platforms/MUXI_C500/anima_yume/run.sh \
  --prompt 'a train at a snowy station' --seed 42 --output /outputs/anima-yume.png
```

The evaluator uses the same 100 GenEval prompts and seeds as A100.
Mean category accuracy was 0.76875 on A100 and 0.73750 on C500.
[GenEval dataset and setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anima_yume
```
