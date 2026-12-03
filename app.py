"""Точка входа сервера."""

import uvicorn
from fastapi import FastAPI

from config import SERVER_HOST, SERVER_PORT

app = FastAPI(title="Анализ ЭКГ: QRS и ЧСС", version="1.0.0")


if __name__ == "__main__":
    uvicorn.run(app, host=SERVER_HOST, port=SERVER_PORT)
