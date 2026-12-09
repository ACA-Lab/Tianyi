# CREMA-D lip synchronization

The benchmark takes 100 paired videos and WAV files from 19 held-out CREMA-D test actors. It transcodes the videos to 25 fps, then uses seeds 42 through 141 in fixture order. The official SyncNet evaluator reports LSE-C, LSE-D and audio/video offset over face tracks of at least 50 frames. [CREMA-D][source] · [Fixture](fixtures.csv)

~~~sh
python3 -m evaluation.cremad_syncnet.evaluate_MUXIC500
~~~

The C500 reference run scored **6.60238** mean LSE-C across all 100 clips. Use `--score-only` to evaluate a completed run in `--output-dir`. [C500 inference][inference]

[source]: https://github.com/CheyneyComputerScience/CREMA-D/tree/1658cd342dff90010aa843eaeebd53610a08b1dc
[inference]: ../../tianyi/platforms/MUXI_C500/latentsync/README.md

The chunyu-li release uses the same 100 CREMA-D clips and seeds as A100.
On C500, the SyncNet v2 evaluation runs on CPU and reports mean LSE-C.

```sh
python3 -m evaluation.cremad_syncnet.evaluate_MUXIC500 --variant chunyu
```
