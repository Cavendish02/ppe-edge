# LinkedIn drafts (not published)

Numbers come from `eval/results.md` and `eval/browser_bench.json`. Put the demo/repo link in Featured or the first comment, not in the post.

## Draft 1: the trade-off table

I shrank a hard-hat detector to a third of its size. Whether it also got faster depended entirely on where it ran.

YOLO11n, trained on 5,000 public construction-site photos and scored once on 750 photos it never saw:

• FP32: 10.7 MB, mAP50 0.639
• INT8: 3.2 MB, mAP50 0.623 (−1.6 points)
• On the class that matters, a head without a hard hat: 0.932 → 0.923

Speed:
• Server CPU (Kaggle Xeon): INT8 94.8 ms vs FP32 91.0 ms. No gain.
• In the browser on my 2019 laptop: INT8 237 ms vs FP32 331 ms. 1.4× faster.

Two things went wrong on the way. Quantising the whole network dropped accuracy to zero, and it only recovered when the detection head stayed in FP32. One calibration method also ran out of memory on a 30 GB machine.

Lesson: "INT8 is faster" is a hypothesis. Measure it on the device you'll ship to.

The demo runs entirely in your browser, and the photo never leaves your device. Link in the comments.

#ComputerVision #EdgeAI #ONNX #MachineLearning

## Draft 2: the bug that gave 0.000

My quantised model scored exactly 0.000.

I was converting a YOLO hard-hat detector to INT8 so it could run in a browser. The standard recipe is static quantisation with a few hundred calibration images. Accuracy went from 0.615 to 0.000 on validation.

The cause: the last layers decode box coordinates in pixels, and their value range doesn't survive 8 bits. I kept just those layers in FP32 and the rest INT8. Validation came back to 0.590, and the held-out test score was 0.623 against 0.639 for full precision, at a third of the file size.

Other things I'd tell myself before starting:
• Pick the quantisation variant on the validation split and touch the test split once.
• Log memory. Calibration keeps every layer's activations, and my first runs were OOM-killed.
• Check that each exported file actually loads. My first FP16 file didn't.

Full write-up, with what didn't work, is in the repo. Link in the comments.

#MLOps #Quantization #ComputerVision #ONNX
