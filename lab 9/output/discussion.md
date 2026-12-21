# Discussion: which model performs best

## Measured results (CPU only)

| Model | FPS | ms per frame | Size (MB) | Small objects found | Mean confidence over classes |
|---|---|---|---|---|---|
| YOLOv3 | 2.11 | 475 | 248 | 9 | 0.94 |
| SSD (MobileNet-v1) | 31.89 | 31 | 29 | 10 | 0.85 |
| RetinaNet (ResNet) | 0.77 | 1301 | 228 | 3 | 0.78 |

## Real-time detection
SSD (MobileNet-v1) is the fastest at 31.9 FPS (31 ms per frame). A webcam runs at 30 FPS, so only a model near that rate keeps up with the live feed; slower models drop frames or lag behind the camera.

## Small object recognition
Counts of detections with boxes under 1% of the image area, over the sample images: YOLOv3 9, SSD (MobileNet-v1) 10, RetinaNet (ResNet) 3. There are no ground-truth labels, so a count includes any false alarms and a difference of one or two detections is not meaningful. SSD (MobileNet-v1) has the highest count; the model with a clearly lower count misses more of the small targets at the 0.5 confidence threshold. Higher input resolution and multi-scale outputs (YOLOv3 has three scales, RetinaNet a five-level feature pyramid) are what help small objects; raising the input size improves them further at a large cost in speed.

## Resource-limited systems (CPU only)
SSD (MobileNet-v1) has the smallest file (29 MB). Weighing speed against size, SSD (MobileNet-v1) is the most practical choice on a CPU-only machine. The heavy models need far more memory and time per frame.

## Confidence
YOLOv3 gave the highest mean confidence over the classes it detected (0.94). Confidence is the model's own score, not measured accuracy. No ground-truth labels were used, and the three models calibrate their scores differently (RetinaNet scores are trained with focal loss and run lower), so compare models cautiously.
