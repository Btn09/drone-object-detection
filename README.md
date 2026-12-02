# Small Object Detection in Drone Images

**English** | [Türkçe](README.tr.md)

A detection system that finds 10 classes of objects, such as pedestrians, cars, vans, trucks, buses and motorcycles, in
images taken from drones. The main challenge is how small the objects are: 68% of the objects in the test set are smaller
than 32x32 pixels, and when a ~1400x800 image is resized to 640, a pedestrian shrinks to a few pixels.

The question I tried to answer: **for small objects, is it better to increase the resolution or to split the image into
tiles and scan them, and how much speed is lost?**

- YOLO11s (pretrained on COCO) was fine-tuned on VisDrone at two resolutions: 640 and 1024
- Tiled inference (slicing) is my own code: it splits the image into overlapping tiles, scans each tile separately, merges
  the boxes and deduplicates them with per-class NMS (`src/dilimleme.py`)
- 7 inference configurations were compared with COCO metrics, by object size (small / medium / large)
- Speed: PyTorch FP32/FP16 on GPU, ONNX on CPU
- FastAPI service, Gradio demo, tests, Dockerfile

![example detection](reports/figures/ornek_tespit.jpg)

## Data

[VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset): 6,471 training, 548 validation and 1,610 test (test-dev)
images; ~457k labeled objects in total. I removed boxes labeled "ignored region" and "others". Configuration choices were
made on the validation set; the tables below are on test-dev.

## Results (test-dev, 1,610 images)

| Model | Inference | AP | AP50 | AP small | AP medium | AP large | Time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 640 | full image, 640 | 0.168 | 0.291 | 0.080 | 0.259 | 0.391 | 9 ms |
| 640 | full image, 1024 | 0.202 | 0.354 | 0.117 | 0.297 | 0.360 | 10 ms |
| 640 | tiled (640 tiles) | 0.202 | 0.354 | 0.122 | 0.283 | 0.354 | 30 ms |
| 1024 | full image, 1024 | 0.221 | 0.382 | 0.119 | 0.332 | **0.468** | 9 ms |
| 1024 | **full image, 1536** | **0.248** | 0.423 | **0.157** | **0.353** | 0.379 | **12 ms** |
| 1024 | tiled (1024 tiles) | 0.245 | 0.419 | 0.147 | 0.353 | 0.434 | 28 ms |
| 1024 | tiled (640 tiles upscaled to 1024) | **0.248** | **0.425** | 0.156 | 0.343 | 0.432 | 60 ms |

AP: COCO AP@[.5:.95], at most 500 detections per image. Time: per image on an RTX 5070 Ti, including pre- and post-processing.

![AP by size](reports/figures/boyuta_gore_ap.png)

### What I learned

- **Resolution is the most important factor.** AP on small objects goes from 0.080 (640) to 0.157 (1536), i.e. it
  doubles, while time only goes from 9 ms to 12 ms.
- **Tiled inference works, but it is not the best option here.** On the 640 model it raises small-object AP from 0.080 to
  0.122, but running the same model on the full image at 1024 gives almost the same result (0.117) three times faster. On
  the 1024 model the best tiled configuration and the full image at 1536 give the same AP, but the tiled one is 5 times
  slower. Tiled inference becomes worthwhile when the image is too large to fit in GPU memory (e.g. 4K, satellite).
- **The opposite effect on large objects:** at 1536, AP on large objects drops (0.468 → 0.379); the model never saw
  objects of that size during training. Tiled configurations also include a full-image pass, so large objects are kept.
  That is why the service defaults to full image at 1536 and offers tiled inference as an option.
- **Hard classes:** car reaches AP50 0.81 and bus 0.60, while bicycle (0.21), awning tricycle (0.22) and people
  (sitting/standing, 0.28) are hard. They are very small and have few examples in training.

![AP50 by class](reports/figures/sinif_ap50.png)

### Speed

| Model | Format | Time | FPS |
| --- | --- | --- | --- |
| 640 | PyTorch FP32, GPU | 8.8 ms | 113 |
| 640 | PyTorch FP16, GPU | 6.1 ms | 163 |
| 640 | ONNX Runtime, CPU | 21.7 ms | 46 |
| 1024 | PyTorch FP32, GPU | 9.8 ms | 102 |
| 1024 | PyTorch FP16, GPU | 7.3 ms | 137 |
| 1024 | ONNX Runtime, CPU | 71.4 ms | 14 |

On a field computer without a GPU, the 640 model runs close to real time (46 FPS) with ONNX.

### Training

| Model | Epochs | Batch | Time (RTX 5070 Ti) | Validation mAP50 / mAP50-95 |
| --- | --- | --- | --- | --- |
| YOLO11s, 640 | 100 | 16 | ~1 hour | 0.393 / 0.225 |
| YOLO11s, 1024 | 60 | 8 | ~1.3 hours | 0.510 / 0.309 |

(The last column is Ultralytics' own validation metric; the COCO evaluation in the tables above uses slightly different settings.)

![training curves](reports/figures/egitim_egrileri.png)

## API and demo

```bash
uvicorn api.app:app            # http://127.0.0.1:8000/docs
python demo.py                 # http://127.0.0.1:7860
```

| Endpoint | Description |
| --- | --- |
| `POST /tespit` | Objects in the image and class counts (`parcali` = tiled, `esik` = threshold parameters) |
| `POST /tespit/gorsel` | JPEG with the boxes drawn |

```bash
curl -F "dosya=@ornekler/drone_2.jpg" http://127.0.0.1:8000/tespit
```
```json
{"toplam": 73, "sayim": {"araba": 46, "yaya": 9, "minibüs": 8, "otobüs": 7, "motosiklet": 2, "kamyon": 1},
 "nesneler": [{"sinif": "otobüs", "skor": 0.914, "kutu": [943.3, 339.1, 987.9, 426.5]}, "..."]}
```

(Class names are in Turkish: araba = car, yaya = pedestrian, minibüs = van, otobüs = bus, motosiklet = motorcycle, kamyon = truck.)

With Docker (CPU):

```bash
docker build -t drone-object-detection .
docker run -p 8000:8000 drone-object-detection
```

## Running

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Trained models are in `models/`. To reproduce from scratch, put the VisDrone2019-DET zip files in `data/indirme/`:

```bash
python -m src.veri                                   # convert to YOLO and COCO format
python -m src.egit --imgsz 640 --epochs 100 --ad yolo11s_640
python -m src.egit --imgsz 1024 --epochs 60 --batch 8 --ad yolo11s_1024
python -m src.degerlendir --bolum test               # 7 inference configurations
python -m src.hiz                                    # speed and ONNX
python -m src.grafikler
pytest
```

## Project structure

```
src/
  veri.py          VisDrone -> YOLO and COCO format
  egit.py          YOLO11 fine-tuning
  dilimleme.py     tiled inference and merging
  degerlendir.py   COCO metrics, AP by size and class
  hiz.py           ONNX export and speed measurement
  cikarim.py       single image detection (for the API and demo)
  grafikler.py     README figures
api/app.py         FastAPI service
demo.py            Gradio interface
models/            trained weights
reports/           result tables, training logs, figures
```

## Limitations

- In evaluation I removed the "ignored region" boxes instead of masking them, so the results are not directly comparable
  with VisDrone's official evaluation tool.
- Objects cut at tile borders can sometimes remain as two half boxes; box merging (e.g. NMM) instead of NMS could reduce this.
- Only one model size (s) was tried; larger models (m, l) give higher AP but are slower.

## References and licenses

- P. Zhu et al. *Detection and Tracking Meet Drones Challenge.* IEEE TPAMI, 2021 (VisDrone).
- F. Akyon et al. *Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection.* ICIP 2022 (the idea of tiled inference).
- Model training and inference were done with [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- The images in `ornekler/` are from the VisDrone test set; the dataset may only be used for non-commercial research.

## Author

Batın Dikilitaş, Kocaeli University, Artificial Intelligence and Machine Learning
