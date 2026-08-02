# Smart Retail & Customer Intelligence Platform

A FastAPI academic capstone that combines the three trained computer-vision/NLP
models with a hybrid retail-support chatbot behind one dashboard, documented REST
API, and Docker deployment.

## What it demonstrates

| Module | Model / approach | API route |
| --- | --- | --- |
| Product classification | MobileNetV2 trained on Fashion-MNIST | `POST /classify-product` |
| OpenCV preprocessing | Resize, grayscale, blur, Canny edges, and Haar face boxes | `services/cv_utils.py` |
| Returning-customer recognition | face_recognition encodings compared with `face_db.pkl` | `POST /recognize-face` |
| Sentiment analysis | TF-IDF + Logistic Regression | `POST /analyze-sentiment` |
| Retail support chatbot | Exact FAQ rules + trained TF-IDF + Logistic Regression fallback | `POST /chatbot` |
| Activity dashboard | SQLite-backed demo metrics | `GET /dashboard/stats` |

## Project structure

```text
models/       Saved ML artifacts (.h5 and .pkl)
notebooks/    Original model-training notebooks
services/     FastAPI service logic for NLP, vision, chatbot, and storage
data/         Custom chatbot intents, dataset sources, and generated SQLite logs
static/       Browser dashboard JavaScript and CSS
templates/    Browser dashboard HTML
tests/        API integration tests
main.py       FastAPI application entry point
```

## Run locally

Use Python 3.10 or 3.11 because TensorFlow and face-recognition dependencies are
not currently supported on every newer Python release.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet omw-1.4
python train_chatbot.py
uvicorn main:app --reload
```

Open <http://127.0.0.1:8000> to use the dashboard. Interactive Swagger API docs
are automatically available at <http://127.0.0.1:8000/docs>.

## Run with Docker

```bash
docker build -t smart-retail .
docker run --rm -p 8000:8000 -v "$(pwd)/data:/app/data" smart-retail
```

The volume preserves the SQLite demonstration logs outside the container.

## API examples

```bash
curl -X POST http://127.0.0.1:8000/chatbot \
  -H 'Content-Type: application/json' \
  -d '{"message":"Can I pay with UPI?"}'

curl -X POST http://127.0.0.1:8000/analyze-sentiment \
  -H 'Content-Type: application/json' \
  -d '{"text":"Excellent quality and perfect fitting."}'

curl -X POST http://127.0.0.1:8000/classify-product \
  -F 'file=@sample_product.jpg'

curl -X POST http://127.0.0.1:8000/recognize-face \
  -F 'file=@sample_face.jpg'
```

`GET /health` reports which model services successfully loaded. FastAPI validates
JSON request bodies with Pydantic, and `/docs` documents every API route. Set
`SMART_RETAIL_API_KEY` before starting the service to require an `X-API-Key`
header on API requests. When it is enabled, enter that same key in the dashboard's
optional API-key field; the dashboard, static files, and API documentation remain public.

## Train the chatbot model

The chatbot is intentionally a hybrid, not a generative model. It first matches an
exact FAQ phrase from `data/intents.json`. If there is no exact match, it uses
`models/chatbot_model.pkl`, a TF-IDF + Logistic Regression classifier trained by:

```bash
python train_chatbot.py
```

There are 20 retail intents and 100 custom example queries. Add examples to
`data/intents.json`, then rerun the training script to improve it. The saved
model is included at `models/chatbot_model.pkl` so the API is runnable immediately.

## Datasets and model files

The public datasets, licences, and notebook retraining instructions are listed in
[data/README.md](data/README.md). The project uses Fashion-MNIST, the Kaggle
Women's E-Commerce Clothing Reviews dataset, and consenting LFW demonstration
samples. Datasets are deliberately not committed; they must be downloaded from the
linked sources before rerunning the notebooks.

The repository includes these trained artifacts:

| Artifact | Created by | Purpose |
| --- | --- | --- |
| `models/product_classifier.h5` | `01_product_classifier_training.ipynb` | Fashion product category prediction |
| `models/face_db.pkl` | `02_face_recognition_setup.ipynb` | Consent-based LFW face encodings |
| `models/sentiment_model.pkl`, `models/vectorizer.pkl` | `03_sentiment_model_training.ipynb` | Customer-feedback sentiment |
| `models/chatbot_model.pkl` | `train_chatbot.py` | FAQ intent-classification fallback |

## Tests

```bash
python -m unittest discover -s tests -v
```

## Data, privacy, and ethical use

Dataset sources and retraining instructions are in [data/README.md](data/README.md).
The face-recognition module is strictly an academic LFW demonstration. A real retail
deployment would require explicit opt-in consent, a retention policy, bias testing,
secure handling of biometric templates, access controls, and a non-biometric service
alternative for every customer.
