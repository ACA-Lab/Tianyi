# PaintUnicorn perspective repair

The test uses synchronized 1920 × 1080 frames from the fixed PaintUnicorn cam00 and cam15 YUV420 streams. The downloader selects their two compressed members from the 11.1 GB Zenodo archive (771 MB transferred, 1.87 GB of decoded camera data). It extracts frames 3, 9, …, 297, converts limited-range BT.709 to RGB, and applies the frozen inverse perspective transform with black fill to cam00. Both images are fitted inside 768 × 512 to produce the recorded 768 × 432 model and Judge inputs. The same Chinese repair instruction is used throughout, with seeds 42–91. [Dataset by Eva Dubar, Sarah Fachada, Daniele Bonatto and Gauthier Lafruit](https://doi.org/10.5281/zenodo.16317040) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The Judge sees the damaged image, the reference view and the generated output in order. Its fixed task rubric describes the perspective repair and blank-region reconstruction without any sharp target image. It assigns three integer ratings per sample. The published value divides the rounded 50-sample mean by five. [Judge implementation](../imgedit/README.md)

## MetaX C500

Build the [shared C500 image](../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`. The C500 evaluator uses the same camera members, frame extraction and Judge rubric as A100.

~~~sh
python3 -m evaluation.paintunicorn.evaluate_MUXIC500 --model qwen_gaussian_splash
~~~
