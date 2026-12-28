import json

from geoprivacy_eval.geolocate import completed_filenames


def test_failed_rows_are_retried_on_resume(tmp_path):
    path = tmp_path / "preds.jsonl"
    rows = [
        {"filename": "ok.jpg", "parsed": {"api_error": False, "parse_error": False}},
        {"filename": "failed.jpg", "error": "timeout", "parsed": {"api_error": True, "parse_error": False}},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert completed_filenames(path) == {"ok.jpg"}
