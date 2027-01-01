"""HTTP API: upload a slip photo, get validated fields back; review queue for humans."""
import io
import os
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel

from slipcheck.db import Store
from slipcheck.pipeline import demo_extractor, gemini_extractor, load_confidence_model, process_slip


class Correction(BaseModel):
    field: str
    row: int | None = None
    value: str | None


class Resolution(BaseModel):
    corrections: list[Correction] = []
    reviewer: str | None = None


def create_app(extractor=None, store=None, confidence_model=None, upload_dir="data/uploads") -> FastAPI:
    if extractor is None:
        extractor = demo_extractor() if os.environ.get("SLIPCHECK_DEMO") == "1" else gemini_extractor()
    store = store or Store()
    confidence_model = confidence_model or load_confidence_model()
    uploads = Path(upload_dir)
    uploads.mkdir(parents=True, exist_ok=True)

    app = FastAPI(title="slipcheck",
                  description="Handwritten delivery-slip extraction that knows when it doesn't know.")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/extract")
    def extract(file: UploadFile = File(...)):
        try:
            img = Image.open(io.BytesIO(file.file.read())).convert("RGB")
        except Exception:
            raise HTTPException(status_code=400, detail="File is not an image")
        path = uploads / f"{uuid.uuid4().hex}.jpg"     # random name: never trust the uploaded filename
        img.save(path, quality=92)
        result = process_slip(str(path), extractor, confidence_model)
        return {"id": store.add(str(path), result), **result}

    @app.get("/queue")
    def queue():
        """Slips waiting for a human, riskiest first; within a slip, least confident field first."""
        out = []
        for rec in store.queue():
            review = sorted((f for f in rec["result"]["fields"] if f["status"] == "review"),
                            key=lambda f: f["confidence"])
            out.append({"id": rec["id"], "created_at": rec["created_at"], "fields_to_review": review})
        out.sort(key=lambda s: s["fields_to_review"][0]["confidence"] if s["fields_to_review"] else 1.0)
        return out

    @app.get("/slips/{slip_id}")
    def get_slip(slip_id: int):
        rec = store.get(slip_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Slip not found")
        return rec

    @app.get("/slips/{slip_id}/image")
    def get_image(slip_id: int):
        rec = store.get(slip_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Slip not found")
        return FileResponse(rec["image_path"], media_type="image/jpeg")

    @app.post("/queue/{slip_id}/resolve")
    def resolve(slip_id: int, body: Resolution):
        if not store.resolve(slip_id, [c.model_dump() for c in body.corrections], body.reviewer):
            raise HTTPException(status_code=404, detail="Slip not found")
        return {"id": slip_id, "resolved": True}

    return app
