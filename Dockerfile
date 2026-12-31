FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 HOST=0.0.0.0 PORT=5000
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchvision==0.21.0 && pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY frontend/ frontend/
COPY models/best_model.pth models/
COPY dataset/demo/ dataset/demo/
EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:5000/health',timeout=3)"
CMD ["python", "src/app.py"]
