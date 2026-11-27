#!/usr/bin/env python3
"""Preview dashboard for the adaptive FCEV-hydrogen co-optimization model."""

import csv
import json
from pathlib import Path

from flask import Flask, jsonify, send_from_directory

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
WEB = Path(__file__).resolve().parent

app = Flask(__name__, static_folder=str(WEB), static_url_path="")


def _csv(name):
    path = RESULTS / name
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@app.get("/")
def index():
    return send_from_directory(WEB, "index.html")


@app.get("/api/summary")
def api_summary():
    p = RESULTS / "summary.json"
    if not p.exists():
        return jsonify({"error": "run the model first"}), 404
    with open(p, encoding="utf-8") as f:
        return jsonify(json.load(f))


@app.get("/api/performance")
def api_perf():
    return jsonify(_csv("performance_comparison.csv"))


@app.get("/api/training")
def api_train():
    return jsonify(_csv("dqn_training.csv"))


@app.get("/api/ems")
def api_ems():
    rows = _csv("ems_results.csv")
    if len(rows) > 1800:
        step = max(1, len(rows) // 900)
        rows = rows[::step]
    return jsonify(rows)


@app.get("/api/pareto")
def api_pareto():
    return jsonify(_csv("pareto_front.csv"))


@app.get("/api/mc")
def api_mc():
    rows = _csv("monte_carlo_results.csv")
    if len(rows) > 2000:
        step = max(1, len(rows) // 1500)
        rows = rows[::step]
    return jsonify(rows)


@app.get("/figures/<path:name>")
def figures(name):
    return send_from_directory(FIGURES, name)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=False)
