# JoyHallo SyncNet evaluation

The benchmark uses the author's Mandarin audio and reference portrait. It scores the full 422-frame video at 25 fps with SyncNet and reports lip-sync confidence, minimum distance and frame offset. [Author examples](https://github.com/jdh-algo/JoyHallo/tree/dbbe5b2db754ff1e707bdde3fc41a23b585aea17/examples)

~~~sh
python3 -m evaluation.joyhallo_syncnet.evaluate
python3 -m evaluation.joyhallo_syncnet.evaluate_MUXIC500 --model joyhallo_v1
~~~

The C500 reference confidence was **7.36870** with an offset of **−1 frame**. Use `--score-only` with a C500 output directory containing `generated.mp4` and `0.wav`. [C500 inference](../../tianyi/platforms/MUXI_C500/joyhallo_v1/README.md)
