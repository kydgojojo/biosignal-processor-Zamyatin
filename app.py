"""REST API для загрузки и анализа ЭКГ."""

import math
from typing import Literal

import uvicorn
from fastapi import FastAPI, UploadFile, File, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

import config
from signal_processor import process_biosignal


class Features(BaseModel):
    mean_amplitude: float
    std_amplitude: float
    r_peak_count: int
    rr_count: int
    rr_mode_bin_count: int | None
    rr_histogram_bin_width_seconds: float
    mean_heart_rate_bpm: float | None
    triangular_index: float | None


class AnalysisResult(BaseModel):
    status: Literal["success"]
    fs: float
    raw_signal: list[float]
    filtered_signal: list[float]
    detected_events: list[int]
    calculated_features: Features


class ErrorResult(BaseModel):
    status: Literal["error"]
    detail: str


app = FastAPI(
    title="Universal Bio-Signal Processing Server",
    description="REST API для фильтрации и извлечения параметров ЭКГ.",
    version="1.0.0",
)


@app.exception_handler(HTTPException)
async def http_error(_request: Request, error: HTTPException) -> JSONResponse:
    return JSONResponse(status_code=error.status_code, headers=error.headers,
                        content={"status": "error", "detail": str(error.detail)})


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, error: RequestValidationError) -> JSONResponse:
    entry = error.errors()[0]
    location = ".".join(map(str, entry["loc"]))
    detail = f"{location}: {entry['msg']}"
    return JSONResponse(status_code=422, content={"status": "error", "detail": detail})


def parse_samples(contents: bytes, column: int) -> list[float]:
    samples = []
    expected_columns = None
    for line_number, line in enumerate(contents.decode("utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ";" in line:
            fields = line.split(";")
        elif "," in line:
            fields = line.split(",")
        else:
            fields = line.split()

        if expected_columns is None:
            expected_columns = len(fields)
            if column >= expected_columns:
                raise ValueError(f"Столбец {column} отсутствует в файле")
        if len(fields) != expected_columns:
            raise ValueError(f"Строка {line_number}: изменилось число столбцов")
        try:
            values = [float(field) for field in fields]
        except ValueError as exc:
            raise ValueError(f"Строка {line_number}: все значения должны быть числами") from exc
        if not all(map(math.isfinite, values)):
            raise ValueError(f"Строка {line_number}: все числа должны быть конечными")
        samples.append(values[column])
    return samples


@app.post(
    "/analyze",
    summary="Обработать загруженный файл сигнала",
    response_model=AnalysisResult,
    responses={400: {"model": ErrorResult}, 422: {"model": ErrorResult}},
)
async def analyze_signal(
    file: UploadFile = File(..., description="Файл .txt или .csv с числовыми отсчётами"),
    fs: float = Query(config.DEFAULT_FS, gt=0, description="Частота дискретизации сигнала в Гц"),
    column: int = Query(0, ge=0, description="Номер столбца, начиная с нуля"),
    low_cut: float = Query(config.LOW_CUT_HZ, gt=0, description="Нижняя граница полосы, Гц"),
    high_cut: float = Query(config.HIGH_CUT_HZ, gt=0, description="Верхняя граница полосы, Гц"),
    prominence: float | None = Query(None, ge=0, description="Минимальная выраженность пика интеграла"),
):
    # Валидация расширения файла.
    if not (file.filename or "").lower().endswith((".txt", ".csv")):
        raise HTTPException(status_code=400, detail="Разрешены только файлы .txt и .csv")

    # Чтение файла и конвертация строк в массив чисел.
    try:
        contents = await file.read(config.MAX_FILE_BYTES + 1)
        if len(contents) > config.MAX_FILE_BYTES:
            raise ValueError(f"Размер файла превышает {config.MAX_FILE_BYTES} байт")
        raw_signal = await run_in_threadpool(parse_samples, contents, column)
        if not raw_signal:
            raise ValueError("Файл пуст или не содержит числовых данных")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Ошибка при парсинге файла: {exc}") from exc

    # Запуск конвейера обработки биосигналов.
    try:
        analysis_result = await run_in_threadpool(
            process_biosignal, raw_signal, fs=fs,
            low_cut=low_cut, high_cut=high_cut, prominence=prominence,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "success", "fs": fs, **analysis_result}


if __name__ == "__main__":
    uvicorn.run("app:app", host=config.SERVER_HOST, port=config.SERVER_PORT, reload=True)
