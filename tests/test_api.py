import copy
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from slipcheck.api import create_app
from slipcheck.confidence import FEATURES
from slipcheck.db import Store
from slipcheck.pipeline import score

GOOD = {
    "slip_number": "A-1042", "supplier": "Green Valley Produce", "delivery_date": "12/01/2026",
    "items": [{"description": "Roma Tomatoes", "quantity": "2", "unit": "case",
               "unit_price": "18.50", "line_total": "37.00"}],
    "grand_total": "37.00", "received_by": "J. Patel",
}
CONF = {"features": FEATURES, "weights": [0.0] * len(FEATURES), "intercept": 3.0}


def fake(main, second=None):
    def run(path, second_opinion):
        return copy.deepcopy(second if (second_opinion and second is not None) else main)
    return run


def client_for(tmp_path, main, second=None):
    app = create_app(fake(main, second), Store(str(tmp_path / "test.db")), CONF, upload_dir=tmp_path)
    return TestClient(app)


def upload(client):
    buf = io.BytesIO()
    Image.new("RGB", (40, 40), "white").save(buf, format="JPEG")
    return client.post("/extract", files={"file": ("slip.jpg", buf.getvalue(), "image/jpeg")})


def test_health(tmp_path):
    assert client_for(tmp_path, GOOD).get("/health").json() == {"status": "ok"}


def test_clean_slip_is_auto_approved(tmp_path):
    client = client_for(tmp_path, GOOD)
    body = upload(client).json()
    assert body["status"] == "auto_approved"
    assert all(f["status"] == "approved" for f in body["fields"])
    assert client.get("/queue").json() == []


def test_disagreement_sends_field_to_review(tmp_path):
    second = copy.deepcopy(GOOD)
    second["delivery_date"] = "12/07/2026"
    client = client_for(tmp_path, GOOD, second)
    body = upload(client).json()
    date = next(f for f in body["fields"] if f["field"] == "delivery_date")
    assert body["status"] == "needs_review" and date["status"] == "review"
    assert "second reading disagreed" in date["reasons"][0]
    assert client.get("/queue").json()[0]["fields_to_review"][0]["field"] == "delivery_date"


def test_math_error_is_flagged(tmp_path):
    bad = copy.deepcopy(GOOD)
    bad["items"][0]["quantity"] = "1"
    body = upload(client_for(tmp_path, bad)).json()
    assert body["status"] == "needs_review"
    assert "line_math" in {f["rule"] for f in body["flags"]}


def test_resolve_removes_slip_from_queue(tmp_path):
    bad = copy.deepcopy(GOOD)
    bad["received_by"] = None
    client = client_for(tmp_path, bad)
    slip_id = upload(client).json()["id"]
    resp = client.post(f"/queue/{slip_id}/resolve",
                       json={"corrections": [{"field": "received_by", "value": "J. Patel"}], "reviewer": "test"})
    assert resp.json()["resolved"] is True
    assert client.get("/queue").json() == []
    assert client.get(f"/slips/{slip_id}").json()["corrections"][0]["value"] == "J. Patel"


def test_unknown_slip_is_404(tmp_path):
    client = client_for(tmp_path, GOOD)
    assert client.post("/queue/999/resolve", json={"corrections": []}).status_code == 404


def test_non_image_upload_is_rejected(tmp_path):
    client = client_for(tmp_path, GOOD)
    resp = client.post("/extract", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert resp.status_code == 400


def test_score_matches_logistic_formula():
    assert score({name: 0.0 for name in FEATURES}, CONF) == pytest.approx(1 / (1 + 2.718281828 ** -3.0), rel=1e-6)
