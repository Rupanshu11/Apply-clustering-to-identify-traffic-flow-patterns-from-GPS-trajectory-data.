from flask import Flask, redirect, render_template, request, url_for
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from datetime import datetime
from pathlib import Path
import json

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
HISTORY_FILE = DATA_DIR / "history.json"
SETTINGS_FILE = DATA_DIR / "settings.json"
OUTPUT_FILE = BASE_DIR / "static" / "output.csv"

DEFAULT_SETTINGS = {
    "n_clusters": 3,
    "sample_step": 10,
    "max_segment_km": 0.35,
    "max_segment_seconds": 120,
    "max_segment_speed_kmh": 90,
    "theme": "dark",
    "map_type": "openstreetmap",
}


def ensure_data_files():
    DATA_DIR.mkdir(exist_ok=True)
    if not HISTORY_FILE.exists():
        HISTORY_FILE.write_text("[]", encoding="utf-8")
    if not SETTINGS_FILE.exists():
        SETTINGS_FILE.write_text(json.dumps(DEFAULT_SETTINGS, indent=2), encoding="utf-8")


def load_history():
    ensure_data_files()
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_history(history):
    ensure_data_files()
    HISTORY_FILE.write_text(json.dumps(history, indent=2), encoding="utf-8")


def load_settings():
    ensure_data_files()
    try:
        stored = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except Exception:
        stored = {}
    merged = DEFAULT_SETTINGS.copy()
    merged.update(stored)
    return merged


def save_settings(settings):
    ensure_data_files()
    SETTINGS_FILE.write_text(json.dumps(settings, indent=2), encoding="utf-8")


def dashboard_stats():
    history = load_history()
    latest = history[-1] if history else None
    return {
        "files_processed": len(history),
        "clusters_found": latest["clusters"] if latest else 0,
        "recent_runs": list(reversed(history[-5:])),
    }


@app.route("/", methods=["GET", "POST"])
def index():
    settings = load_settings()
    stats = dashboard_stats()

    if request.method == "POST":
        file = request.files.get("file")
        if not file or not file.filename:
            return render_template("index.html", error="Please choose a .plt file before uploading.", stats=stats, settings=settings)

        if not file.filename.lower().endswith(".plt"):
            return render_template("index.html", error="Only .plt files are supported.", stats=stats, settings=settings)
        n_clusters = min(6, int(settings.get("n_clusters", 3)))

        try:
            data = pd.read_csv(file, skiprows=6, header=None)
            data.columns = ["latitude", "longitude", "unused", "altitude", "days", "date", "time"]
            data["datetime"] = pd.to_datetime(data["date"] + " " + data["time"])
            data = data.sort_values(by="datetime")
            data["lat_diff"] = data["latitude"].diff()
            data["lon_diff"] = data["longitude"].diff()
            data["time_diff"] = data["datetime"].diff().dt.total_seconds()
            data["distance"] = np.sqrt(data["lat_diff"] ** 2 + data["lon_diff"] ** 2)
            data["speed"] = data["distance"] / data["time_diff"]
            data = data.dropna()

            if len(data) < max(n_clusters, 3):
                return render_template("index.html", error="Not enough valid GPS points found in file.", stats=stats, settings=settings)

            X = data[["latitude", "longitude", "speed"]]
            kmeans = KMeans(n_clusters=n_clusters, random_state=0)
            data["cluster"] = kmeans.fit_predict(X)
            data.to_csv(OUTPUT_FILE, index=False)

            history = load_history()
            history.append(
                {
                    "filename": file.filename,
                    "points": int(len(data)),
                    "clusters": int(data["cluster"].nunique()),
                    "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
            )
            save_history(history[-100:])
        except Exception:
            return render_template(
                "index.html",
                error="Could not parse this file. Please upload a valid .plt track.",
                stats=stats,
                settings=settings,
            )

        return redirect(url_for("map_view"))

    return render_template("index.html", stats=stats, settings=settings)


@app.route("/map")
def map_view():
    return render_template("map.html", settings=load_settings())


@app.route("/clustering-job")
def clustering_job():
    return render_template("jobs.html", settings=load_settings(), stats=dashboard_stats())


@app.route("/history")
def history_page():
    history = list(reversed(load_history()))
    return render_template("history.html", history=history, settings=load_settings())


@app.route("/setting", methods=["GET", "POST"])
def setting_page():
    settings = load_settings()
    if request.method == "POST":
        try:
            settings["n_clusters"] = min(6, max(2, int(request.form.get("n_clusters", settings["n_clusters"]))))
            settings["sample_step"] = max(1, int(request.form.get("sample_step", settings["sample_step"])))
            settings["max_segment_km"] = max(0.05, float(request.form.get("max_segment_km", settings["max_segment_km"])))
            settings["max_segment_seconds"] = max(10, int(request.form.get("max_segment_seconds", settings["max_segment_seconds"])))
            settings["max_segment_speed_kmh"] = max(5, float(request.form.get("max_segment_speed_kmh", settings["max_segment_speed_kmh"])))
            theme = request.form.get("theme", settings["theme"])
            settings["theme"] = theme if theme in ["dark", "light"] else "dark"
            map_type = request.form.get("map_type", settings["map_type"])
            settings["map_type"] = map_type if map_type in ["openstreetmap", "osm_hot"] else "openstreetmap"
            save_settings(settings)
            return render_template("setting.html", settings=settings, success="Settings updated successfully.")
        except ValueError:
            return render_template("setting.html", settings=settings, error="Please enter valid numeric values.")
    return render_template("setting.html", settings=settings)


if __name__ == "__main__":
    app.run(debug=True)