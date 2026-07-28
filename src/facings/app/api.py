"""FastAPI entrypoint for local inference."""

from __future__ import annotations

from fastapi import FastAPI

app = FastAPI(title="Henkel SOS")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
