FROM python:3.10.13
COPY . /opt/rei-ai

WORKDIR /opt/rei-ai

RUN pip install -r requirements.txt --no-cache-dir

EXPOSE 5001

ENTRYPOINT [ "python", "-u", "app.py" ]