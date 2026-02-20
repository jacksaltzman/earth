"""
WorldView — Utility Module
===========================
Functions for OSINT API fetches, image filters, and panoptic detection.

Ethics note: This dashboard uses ONLY publicly available data sources.
No invasive tracking or classified data access is performed.
All APIs used are public and freely accessible.
"""

import io
import time
import logging
from datetime import datetime, timezone
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageDraw, ImageFont, ImageFilter

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

USGS_EARTHQUAKE_URL = (
    "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_hour.geojson"
)
USGS_EARTHQUAKE_DAY_URL = (
    "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_day.geojson"
)
CELESTRAK_TLE_URL = (
    "https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=json"
)
# ADS-B Exchange public endpoint (limited / demo)
ADSB_URL = "https://opensky-network.org/api/states/all"

# Austin, TX default coordinates
DEFAULT_LAT = 30.2672
DEFAULT_LON = -97.7431

# TxDOT camera feed URLs (public Austin traffic cams)
TXDOT_CAM_URLS = [
    {
        "label": "CAM-01  I-35 @ US-290",
        "url": "https://its.txdot.gov/ITS_WEB/FrontEnd/snapshots/Austin/cctv_aus_001.jpg",
    },
    {
        "label": "CAM-02  I-35 @ 51ST",
        "url": "https://its.txdot.gov/ITS_WEB/FrontEnd/snapshots/Austin/cctv_aus_002.jpg",
    },
    {
        "label": "CAM-03  MOPAC @ ENFIELD",
        "url": "https://its.txdot.gov/ITS_WEB/FrontEnd/snapshots/Austin/cctv_aus_003.jpg",
    },
    {
        "label": "CAM-04  I-35 @ RIVERSIDE",
        "url": "https://its.txdot.gov/ITS_WEB/FrontEnd/snapshots/Austin/cctv_aus_004.jpg",
    },
    {
        "label": "CAM-05  US-183 @ BURNET",
        "url": "https://its.txdot.gov/ITS_WEB/FrontEnd/snapshots/Austin/cctv_aus_005.jpg",
    },
    {
        "label": "CAM-06  SH-71 @ I-35",
        "url": "https://its.txdot.gov/ITS_WEB/FrontEnd/snapshots/Austin/cctv_aus_006.jpg",
    },
]

REQUEST_TIMEOUT = 10  # seconds


# ---------------------------------------------------------------------------
# API Fetchers
# ---------------------------------------------------------------------------


def fetch_earthquakes(url: str = USGS_EARTHQUAKE_DAY_URL) -> pd.DataFrame:
    """Fetch recent earthquake data from USGS GeoJSON feed.

    Returns a DataFrame with columns: latitude, longitude, magnitude, place, time, depth.
    Falls back to an empty DataFrame on failure.
    """
    try:
        resp = requests.get(url, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        features = data.get("features", [])
        rows = []
        for f in features:
            props = f.get("properties", {})
            coords = f.get("geometry", {}).get("coordinates", [0, 0, 0])
            rows.append(
                {
                    "longitude": coords[0],
                    "latitude": coords[1],
                    "depth_km": coords[2],
                    "magnitude": props.get("mag", 0),
                    "place": props.get("place", "Unknown"),
                    "time": datetime.fromtimestamp(
                        (props.get("time", 0) or 0) / 1000, tz=timezone.utc
                    ).strftime("%Y-%m-%d %H:%M UTC"),
                }
            )
        return pd.DataFrame(rows)
    except Exception as e:
        logger.warning("Earthquake fetch failed: %s", e)
        return pd.DataFrame(
            columns=["longitude", "latitude", "depth_km", "magnitude", "place", "time"]
        )


def fetch_satellites(limit: int = 50) -> pd.DataFrame:
    """Fetch active satellite positions from Celestrak (JSON GP format).

    Returns a DataFrame with columns: name, inclination, period, eccentricity, epoch.
    Limited to `limit` entries for performance.
    """
    try:
        resp = requests.get(CELESTRAK_TLE_URL, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()[:limit]
        rows = []
        for sat in data:
            rows.append(
                {
                    "name": sat.get("OBJECT_NAME", "UNKNOWN"),
                    "norad_id": sat.get("NORAD_CAT_ID", ""),
                    "inclination": sat.get("INCLINATION", 0),
                    "period_min": sat.get("PERIOD", 0),
                    "eccentricity": sat.get("ECCENTRICITY", 0),
                    "epoch": sat.get("EPOCH", ""),
                    "mean_motion": sat.get("MEAN_MOTION", 0),
                    "raan": sat.get("RA_OF_ASC_NODE", 0),
                }
            )
        return pd.DataFrame(rows)
    except Exception as e:
        logger.warning("Satellite fetch failed: %s", e)
        return pd.DataFrame(
            columns=[
                "name", "norad_id", "inclination", "period_min",
                "eccentricity", "epoch", "mean_motion", "raan",
            ]
        )


def fetch_aircraft(
    lat_min: float = 25.0,
    lat_max: float = 50.0,
    lon_min: float = -130.0,
    lon_max: float = -60.0,
    limit: int = 80,
) -> pd.DataFrame:
    """Fetch live aircraft positions from OpenSky Network.

    Uses bounding box over continental US by default.
    Returns a DataFrame with columns: callsign, latitude, longitude, altitude, velocity, heading.
    """
    try:
        params = {
            "lamin": lat_min,
            "lamax": lat_max,
            "lomin": lon_min,
            "lomax": lon_max,
        }
        resp = requests.get(ADSB_URL, params=params, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        states = data.get("states", []) or []
        rows = []
        for s in states[:limit]:
            if s[6] is None or s[5] is None:
                continue
            rows.append(
                {
                    "callsign": (s[1] or "").strip(),
                    "origin_country": s[2] or "",
                    "longitude": s[5],
                    "latitude": s[6],
                    "altitude_m": s[7] or 0,
                    "velocity_ms": s[9] or 0,
                    "heading": s[10] or 0,
                    "on_ground": s[8],
                }
            )
        return pd.DataFrame(rows)
    except Exception as e:
        logger.warning("Aircraft fetch failed: %s", e)
        return _generate_simulated_aircraft()


def _generate_simulated_aircraft(count: int = 30) -> pd.DataFrame:
    """Generate simulated aircraft data as fallback."""
    np.random.seed(int(time.time()) % 1000)
    lats = np.random.uniform(25, 50, count)
    lons = np.random.uniform(-130, -60, count)
    rows = []
    for i in range(count):
        rows.append(
            {
                "callsign": f"SIM{i:04d}",
                "origin_country": "Simulated",
                "longitude": lons[i],
                "latitude": lats[i],
                "altitude_m": np.random.uniform(3000, 12000),
                "velocity_ms": np.random.uniform(150, 280),
                "heading": np.random.uniform(0, 360),
                "on_ground": False,
            }
        )
    return pd.DataFrame(rows)


def fetch_traffic_cam_image(url: str) -> Optional[Image.Image]:
    """Fetch a single traffic camera snapshot. Returns a PIL Image or None."""
    try:
        resp = requests.get(url, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        return Image.open(io.BytesIO(resp.content)).convert("RGB")
    except Exception as e:
        logger.debug("Camera fetch failed (%s): %s", url, e)
        return None


def generate_placeholder_cam(label: str = "NO SIGNAL", size: tuple = (640, 480)) -> Image.Image:
    """Generate a placeholder 'no signal' image for offline cams."""
    img = Image.new("RGB", size, (5, 5, 5))
    draw = ImageDraw.Draw(img)
    # Draw scan lines
    for y in range(0, size[1], 4):
        draw.line([(0, y), (size[0], y)], fill=(0, 30, 0), width=1)
    # Add noise
    pixels = np.array(img)
    noise = np.random.randint(0, 15, pixels.shape, dtype=np.uint8)
    pixels = np.clip(pixels.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(pixels)
    draw = ImageDraw.Draw(img)
    # Center text
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), label, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(
        ((size[0] - tw) // 2, (size[1] - th) // 2),
        label,
        fill=(0, 255, 0),
        font=font,
    )
    return img


def generate_simulated_traffic(
    center_lat: float = DEFAULT_LAT,
    center_lon: float = DEFAULT_LON,
    count: int = 200,
) -> pd.DataFrame:
    """Generate simulated traffic flow data around a center point."""
    np.random.seed(int(time.time()) % 10000)
    lats = center_lat + np.random.normal(0, 0.03, count)
    lons = center_lon + np.random.normal(0, 0.03, count)
    congestion = np.random.choice(["low", "medium", "high"], count, p=[0.5, 0.3, 0.2])
    speed = []
    for c in congestion:
        if c == "low":
            speed.append(np.random.uniform(45, 65))
        elif c == "medium":
            speed.append(np.random.uniform(20, 44))
        else:
            speed.append(np.random.uniform(0, 19))
    return pd.DataFrame(
        {
            "latitude": lats,
            "longitude": lons,
            "congestion": congestion,
            "speed_mph": speed,
        }
    )


# ---------------------------------------------------------------------------
# Image Filters / Imaging Modes
# ---------------------------------------------------------------------------


def apply_eo_filter(img: Image.Image) -> Image.Image:
    """EO (Electro-Optical) — standard visible mode. Returns image as-is."""
    return img


def apply_flir_filter(img: Image.Image) -> Image.Image:
    """FLIR (thermal/infrared) — apply inferno-like colormap."""
    arr = np.array(img)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    colored = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
    return Image.fromarray(cv2.cvtColor(colored, cv2.COLOR_BGR2RGB))


def apply_night_vision_filter(img: Image.Image, noise_level: int = 25) -> Image.Image:
    """Night vision — green tint with noise grain."""
    arr = np.array(img).astype(np.float32)
    gray = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Green channel dominant
    result = np.zeros((*gray.shape, 3), dtype=np.float32)
    result[:, :, 0] = gray * 0.1   # R
    result[:, :, 1] = gray * 0.9   # G
    result[:, :, 2] = gray * 0.05  # B
    # Add noise
    noise = np.random.normal(0, noise_level, result.shape).astype(np.float32)
    result = np.clip(result + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(result)


def apply_inverted_filter(img: Image.Image) -> Image.Image:
    """Inverted / negative color mode."""
    arr = np.array(img)
    return Image.fromarray(255 - arr)


def apply_sar_filter(img: Image.Image) -> Image.Image:
    """SAR-like — grayscale with edge enhancement."""
    arr = np.array(img)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    # Edge enhancement via Laplacian
    edges = cv2.Laplacian(gray, cv2.CV_64F)
    edges = np.abs(edges)
    edges = (edges / edges.max() * 255).astype(np.uint8) if edges.max() > 0 else edges.astype(np.uint8)
    # Blend original grayscale with edges
    blended = cv2.addWeighted(gray, 0.6, edges, 0.4, 0)
    return Image.fromarray(blended)


FILTER_MAP = {
    "EO (Visible)": apply_eo_filter,
    "FLIR (Thermal)": apply_flir_filter,
    "Night Vision": apply_night_vision_filter,
    "Inverted": apply_inverted_filter,
    "SAR (Radar)": apply_sar_filter,
}


def apply_filter(img: Image.Image, mode: str) -> Image.Image:
    """Apply the selected imaging mode filter to a PIL Image."""
    func = FILTER_MAP.get(mode, apply_eo_filter)
    return func(img)


# ---------------------------------------------------------------------------
# Panoptic / Object Detection (YOLOv8)
# ---------------------------------------------------------------------------

_yolo_model = None


def get_yolo_model():
    """Lazy-load YOLOv8 nano model for fast inference."""
    global _yolo_model
    if _yolo_model is None:
        try:
            from ultralytics import YOLO
            _yolo_model = YOLO("yolov8n.pt")
        except Exception as e:
            logger.warning("Failed to load YOLOv8: %s", e)
            _yolo_model = None
    return _yolo_model


def run_detection(
    img: Image.Image, conf_threshold: float = 0.35
) -> tuple[Image.Image, dict]:
    """Run YOLOv8 detection on a PIL Image.

    Returns:
        (annotated_image, stats_dict)
        stats_dict has keys like 'person', 'car', etc. with counts.
    """
    model = get_yolo_model()
    if model is None:
        return img, {"error": "Model not available"}

    arr = np.array(img)
    results = model.predict(arr, conf=conf_threshold, verbose=False)
    stats: dict[str, int] = {}

    if results and len(results) > 0:
        result = results[0]
        boxes = result.boxes
        for box in boxes:
            cls_id = int(box.cls[0])
            cls_name = result.names.get(cls_id, f"class_{cls_id}")
            conf = float(box.conf[0])
            stats[cls_name] = stats.get(cls_name, 0) + 1

            # Draw bounding box in neon green
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(arr, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label_text = f"{cls_name} {conf:.0%}"
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(arr, (x1, y1 - th - 6), (x1 + tw + 4, y1), (0, 80, 0), -1)
            cv2.putText(
                arr, label_text, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA,
            )

    return Image.fromarray(arr), stats


def format_detection_stats(stats: dict) -> str:
    """Format detection stats dict into a display string."""
    if not stats or "error" in stats:
        return "Detection unavailable"
    if not stats:
        return "No objects detected"
    parts = [f"{name}: {count}" for name, count in sorted(stats.items(), key=lambda x: -x[1])]
    return " | ".join(parts)


# ---------------------------------------------------------------------------
# Satellite Orbit Simulation
# ---------------------------------------------------------------------------


def compute_satellite_ground_tracks(
    sat_df: pd.DataFrame, num_points: int = 60
) -> list[dict]:
    """Compute simplified ground tracks for satellites based on orbital elements.

    Returns a list of dicts with 'name' and 'path' (list of [lat, lon] points).
    This is a simplified visualization — not precise orbital mechanics.
    """
    tracks = []
    for _, row in sat_df.iterrows():
        incl = row.get("inclination", 45)
        raan = row.get("raan", 0)
        period = row.get("period_min", 90)
        if period <= 0:
            period = 90

        # Simplified sinusoidal ground track
        t = np.linspace(0, 2 * np.pi, num_points)
        lats = incl * np.sin(t)
        lons = np.linspace(raan - 180, raan + 180, num_points) % 360 - 180

        path = [[float(lat), float(lon)] for lat, lon in zip(lats, lons)]
        tracks.append({"name": row.get("name", "SAT"), "path": path})

    return tracks


# ---------------------------------------------------------------------------
# Map Color Utilities
# ---------------------------------------------------------------------------


def earthquake_color(magnitude: float) -> str:
    """Return a color string based on earthquake magnitude."""
    if magnitude >= 5.0:
        return "#ff0040"
    elif magnitude >= 3.0:
        return "#ff6600"
    elif magnitude >= 1.0:
        return "#ffaa00"
    return "#ffff00"


def earthquake_radius(magnitude: float) -> float:
    """Return marker radius based on earthquake magnitude."""
    return max(3, magnitude * 4)


def congestion_color(level: str) -> list[int]:
    """Return RGBA color list for traffic congestion level (for pydeck)."""
    if level == "high":
        return [255, 0, 64, 180]
    elif level == "medium":
        return [255, 170, 0, 160]
    return [0, 200, 0, 140]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def get_timestamp() -> str:
    """Return current UTC timestamp string."""
    return datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def data_source_status() -> dict:
    """Check connectivity to each data source. Returns dict of source -> bool."""
    sources = {
        "USGS Earthquakes": USGS_EARTHQUAKE_DAY_URL,
        "Celestrak Satellites": CELESTRAK_TLE_URL,
        "OpenSky Aircraft": ADSB_URL,
    }
    status = {}
    for name, url in sources.items():
        try:
            resp = requests.head(url, timeout=5)
            status[name] = resp.status_code < 400
        except Exception:
            status[name] = False
    # Cams — just check one
    try:
        resp = requests.head(TXDOT_CAM_URLS[0]["url"], timeout=5)
        status["TxDOT Cams"] = resp.status_code < 400
    except Exception:
        status["TxDOT Cams"] = False
    status["Traffic Sim"] = True  # Always available (simulated)
    return status


# ---------------------------------------------------------------------------
# ROADMAP — Future Integrations
# ---------------------------------------------------------------------------

# TODO: VLM (Vision-Language Model) Integration
# - Use CLIP or a similar model (e.g., via Hugging Face Transformers) to allow
#   natural language queries on visual feeds. Example: "Show me all red vehicles."
# - Placeholder function:
# def vlm_query(image: Image.Image, query: str) -> str:
#     """Query an image with natural language using a Vision-Language Model."""
#     pass

# TODO: Weather Overlay
# - Integrate OpenWeatherMap API for temperature, wind, precipitation overlays.
# - Endpoint: https://api.openweathermap.org/data/2.5/weather

# TODO: News / Events Overlay
# - Integrate NewsAPI or GDELT for real-time news geolocation.
# - Plot breaking news markers on the map with headline popups.

# TODO: Maritime Tracking (AIS)
# - Integrate MarineTraffic or AIS public feeds for vessel tracking.
# - Similar visualization to aircraft tracking.
