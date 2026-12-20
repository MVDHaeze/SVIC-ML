# Silicon Valley Image Classifier

A binary image classifier based on the Seefood app developped by Jian Yang in [the TV-show *Silicon Valley*](https://www.youtube.com/watch?v=6ViobQys1iQ)  
The classifier was just a pretext, **my goal** was to experiment more with FastAPI, Docker and AWS (Lambda, Dynamodb) to get experience with how ML models work in production. Ultimately, it helps me to develop some skills in DevOps with implementing a CI/CD pipeline from Github Actions.  

The demo in itself is a fine-tuned ResNet18 (PyTorch), served with FastAPI in Docker, with a small Streamlit app for taking a photo from your phone.
Starting with a basic CNN to play around but ended up with the ImageNet pretrained NN ResNet18 with good result. I did not try a deeper NN (like ResNet50 or more (due to lower end on premises GPU - *aka a RTX2060*)). In the end:
| | |
|---|---|
| Model | ResNet18|
| Loss function | `BCEWithLogitsLoss` |
| Validation accuracy | **~90.7%** (600 balanced images, precision/recall ~0.90 for both classes) |
| Serving | FastAPI + Uvicorn, Docker|
| Demo UI | Streamlit (camera or upload) |



---

## Table of contents

  - [Sampling](#sampling)
  - [Train](#train)
  - [Evaluate](#evaluate)
  - [API](#api)

---

## Sampling

Raw data is a folder of class folders downloaded from Kaggle Food 101 dataset, each containing images:

```
data/images/
├── hot_dog/
├── pizza/
├── salad/
└── ...
```

`constants.py` defines which folders to keep:

```python
IMG_CLASSES = ["hot_dog"]                                       # folder names to keep
```

The sampling script copies every image from the kept folders, then draws an equal number of random images (without overlap) from all the other folders:

```bash
python -m scripts.sampling
```

Output in `DATA_INT_DIR`:

```
<cat>/           # all images of the kept folder
<cat>_others/    # an equal-sized random sample of the other folders
```

Filenames are prefixed with their original folder name to avoid collisions. Missing kept folders are skipped with a warning, and the script fails if none exist or if there are not enough "other" images.

## Train

```bash
python -m src.svic.train
```

- Fine-tunes ResNet18 with ImageNet normalization and light augmentation (flip, rotation, color jitter).
- Uses a stratified, seeded train/validation split (`get_split_indices()` in `utils/helpers.py`), so every script evaluates on the same held-out images.
- Early stopping on validation loss. The best weights are saved to `best_model.pt`

Healthy signs: the loss starts near **0.69**  and decreases, with validation accuracy well above 50%. If the loss starts in the tens, the inputs are not normalized or the model head is wrong.


## Evaluate

```bash
python -m src.svic.predict
```

Prints accuracy, a confusion matrix, and precision/recall for both classes, and saves misclassified images to `03_misclassified/` (named with the model's confidence).


## API

### Endpoints

| Method | Route | Description |
|---|---|---|
| `GET` | `/health` | Liveness check (always open) |
| `POST` | `/predict` | One image, multipart field `file` |
| `POST` | `/predict/batch` | Several images, multipart field `files` |


### Error codes

| Code | Meaning |
|---|---|
| 400 | Not a valid image, or empty file |
| 401 | Missing or wrong API key |
| 413 | File, request, batch, or image dimensions too large |
| 415 | Unsupported format (allowed: JPEG, PNG) |
