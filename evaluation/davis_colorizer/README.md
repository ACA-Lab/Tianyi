# DAVIS colorization

The evaluation uses 100 fixed windows from the DAVIS 2017 validation split. Each window contains 17 frames at 24 fps. The input is a grayscale clip with silence and its first frame. Seeds are 42 through 141 in window order. The scorer center-crops and resizes the RGB references to each prediction's native size before averaging RGB PSNR and uniform-window SSIM over frames. It also computes color distribution consistency (CDC) over lags of 1, 2 and 4 frames. [DAVIS 2017][dataset] · [Window list](windows.json)

~~~sh
python3 -m evaluation.davis_colorizer.evaluate_MUXIC500
~~~

The command downloads the DAVIS archive from ETH Zürich. The C500 result was 20.13691 dB RGB PSNR, 0.664101 SSIM and 0.004421 CDC over all 1,700 frames. Use `--score-only` to score existing predictions in `--output-dir`. [C500 inference][inference]

[dataset]: https://davischallenge.org/davis2017/code.html
[inference]: ../../tianyi/platforms/MUXI_C500/ltx23_colorizer/README.md
