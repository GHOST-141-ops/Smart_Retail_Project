FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NLTK_DATA=/usr/local/share/nltk_data

WORKDIR /app

# dlib/face_recognition needs a compiler and linear-algebra libraries at build time.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    libopenblas-dev \
    liblapack-dev \
    libglib2.0-0 \
    libgomp1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN python train_chatbot.py \
    && python -m nltk.downloader -d "$NLTK_DATA" stopwords wordnet omw-1.4 \
    && mkdir -p /app/data

EXPOSE 8000

# One process prevents multiple copies of the TensorFlow model being loaded.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
