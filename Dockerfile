FROM python:3.10-slim

RUN apt-get update && apt-get install -y \
    espeak \
    espeak-ng \
    libespeak-ng-dev \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/espeak-ng /usr/bin/espeak
ENV PHONEMIZER_ESPEAK_PATH=/usr/bin
ENV PHONEMIZER_ESPEAK_LIBRARY=/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p uploads

EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]