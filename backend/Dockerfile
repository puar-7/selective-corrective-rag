FROM python:3.11-slim 
# default working factory inside the container (all cmds run inside this dir)
WORKDIR /app
#from the host machine, copy requirements.txt to the working dir in the container (no  need to reinstall packages)

COPY requirements.txt .
# docker layer caching: only re-install if requirements.txt changes
RUN pip install --no-cache-dir --default-timeout=1000 -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "backend:app", "--host", "0.0.0.0", "--port", "8000"]
