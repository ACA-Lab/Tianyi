# ThinkSound on VGGSound

```bash
python3 evaluation/vggsound/evaluate_MLU590.py --model thinksound
```

The evaluator reads 100 [test rows](test_rows.txt) from the
[official VGGSound CSV](https://github.com/hche11/VGGSound). Each seed is
42 plus the zero-based row number in the full CSV. Both text inputs use
the category label because VGGSound has no chain-of-thought annotations.

Clips come from YouTube and may be unavailable in some regions. You can
supply the same ten-second clips in `outputs/thinksound/vggsound/videos/`,
named `<youtube_id>_<six-digit start second>.mp4`. An unavailable clip stops
the run so the test set stays fixed.

The scorer averages the stereo channels, resamples to 48 kHz and measures
cosine similarity with [CLAP](https://huggingface.co/laion/clap-htsat-unfused).
The per-clip scores and their mean are in `outputs/thinksound/vggsound/metrics.json`.
This label-based score differs from the paper’s caption protocol.
