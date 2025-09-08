FROM python:3.10

WORKDIR /app

COPY requirements.txt .

RUN pip install --default-timeout=1000 --no-cache-dir -r requirements.txt

COPY app.py .
COPY models/ ./models/

RUN mkdir -p /abnormal_frames /heatmaps /outputs /plots

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]