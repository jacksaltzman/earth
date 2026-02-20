"""
WORLD VIEW — CLASSIFIED INTELLIGENCE DASHBOARD
================================================
A geospatial OSINT dashboard with cyberpunk aesthetics, real-time data
overlays, imaging modes, and panoptic object detection.

Run:  streamlit run app.py

Ethics note: This dashboard uses ONLY publicly available data sources.
No invasive tracking or classified data access is performed.
"""

import time
from datetime import datetime, timezone
from pathlib import Path

import folium
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from folium.plugins import HeatMap
from streamlit_folium import st_folium

from utils import (
    DEFAULT_LAT,
    DEFAULT_LON,
    TXDOT_CAM_URLS,
    apply_filter,
    compute_satellite_ground_tracks,
    congestion_color,
    data_source_status,
    earthquake_color,
    earthquake_radius,
    fetch_aircraft,
    fetch_earthquakes,
    fetch_satellites,
    fetch_traffic_cam_image,
    format_detection_stats,
    generate_placeholder_cam,
    generate_simulated_traffic,
    get_timestamp,
    run_detection,
)

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="WORLD VIEW — CLASSIFIED",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Load Custom CSS
# ---------------------------------------------------------------------------

css_path = Path(__file__).parent / "styles.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------

if "last_refresh" not in st.session_state:
    st.session_state.last_refresh = time.time()
if "earthquake_data" not in st.session_state:
    st.session_state.earthquake_data = None
if "satellite_data" not in st.session_state:
    st.session_state.satellite_data = None
if "aircraft_data" not in st.session_state:
    st.session_state.aircraft_data = None
if "traffic_data" not in st.session_state:
    st.session_state.traffic_data = None
if "cam_images" not in st.session_state:
    st.session_state.cam_images = {}
if "center_lat" not in st.session_state:
    st.session_state.center_lat = DEFAULT_LAT
if "center_lon" not in st.session_state:
    st.session_state.center_lon = DEFAULT_LON

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="classification-banner">
        ▮▮ UNCLASSIFIED // FOR DEMONSTRATION PURPOSES ONLY ▮▮
    </div>
    <div class="worldview-header">
        <h1>WORLD VIEW — CLASSIFIED</h1>
        <div class="subtitle">GEOSPATIAL INTELLIGENCE OPERATIONS CENTER</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown(
        '<div class="panel-label">⬡ CONTROL PANEL</div>', unsafe_allow_html=True
    )

    # Location search
    st.markdown(
        '<div class="panel-label">◉ LOCATION</div>', unsafe_allow_html=True
    )
    loc_input = st.text_input(
        "Search coordinates (lat, lon)",
        value=f"{st.session_state.center_lat}, {st.session_state.center_lon}",
        help="Enter latitude, longitude (e.g., 30.2672, -97.7431 for Austin)",
    )
    try:
        parts = [p.strip() for p in loc_input.split(",")]
        if len(parts) == 2:
            st.session_state.center_lat = float(parts[0])
            st.session_state.center_lon = float(parts[1])
    except ValueError:
        pass

    st.markdown("---")

    # Data layers
    st.markdown(
        '<div class="panel-label">◉ DATA LAYERS</div>', unsafe_allow_html=True
    )
    show_earthquakes = st.checkbox("Earthquakes (USGS)", value=True)
    show_satellites = st.checkbox("Satellites (Celestrak)", value=True)
    show_aircraft = st.checkbox("Aircraft (OpenSky)", value=True)
    show_traffic = st.checkbox("Traffic Flow (Simulated)", value=True)
    show_cams = st.checkbox("Traffic Cameras (TxDOT)", value=True)

    st.markdown("---")

    # Imaging mode
    st.markdown(
        '<div class="panel-label">◉ IMAGING MODE</div>', unsafe_allow_html=True
    )
    imaging_mode = st.radio(
        "Select filter",
        ["EO (Visible)", "FLIR (Thermal)", "Night Vision", "Inverted", "SAR (Radar)"],
        index=0,
    )

    st.markdown("---")

    # Detection
    st.markdown(
        '<div class="panel-label">◉ DETECTION</div>', unsafe_allow_html=True
    )
    enable_detection = st.checkbox("Enable Object Detection (YOLOv8)", value=False)
    detection_conf = st.slider(
        "Confidence threshold", 0.1, 0.9, 0.35, 0.05,
        disabled=not enable_detection,
    )

    st.markdown("---")

    # Refresh control
    st.markdown(
        '<div class="panel-label">◉ REFRESH</div>', unsafe_allow_html=True
    )
    refresh_interval = st.slider("Auto-refresh (seconds)", 10, 120, 60, 10)
    if st.button("⟳ REFRESH NOW"):
        st.session_state.last_refresh = 0  # Force refresh
        st.rerun()

    # Zoom
    map_zoom = st.slider("Map Zoom Level", 2, 18, 10)

    st.markdown("---")

    # System info
    st.markdown(
        '<div class="panel-label">◉ SYSTEM STATUS</div>', unsafe_allow_html=True
    )
    st.markdown(
        f'<span style="color: #00ffff; font-size: 0.65rem;">'
        f"⏱ {get_timestamp()}</span>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Data Loading (with caching / refresh logic)
# ---------------------------------------------------------------------------

current_time = time.time()
needs_refresh = (current_time - st.session_state.last_refresh) > refresh_interval


@st.cache_data(ttl=60)
def load_earthquakes():
    return fetch_earthquakes()


@st.cache_data(ttl=300)
def load_satellites():
    return fetch_satellites(limit=40)


@st.cache_data(ttl=30)
def load_aircraft():
    return fetch_aircraft(limit=60)


def load_traffic():
    return generate_simulated_traffic(
        st.session_state.center_lat, st.session_state.center_lon
    )


if needs_refresh:
    st.session_state.last_refresh = current_time
    # Clear caches on manual refresh
    load_earthquakes.clear()
    load_aircraft.clear()

eq_df = load_earthquakes() if show_earthquakes else pd.DataFrame()
sat_df = load_satellites() if show_satellites else pd.DataFrame()
ac_df = load_aircraft() if show_aircraft else pd.DataFrame()
traffic_df = load_traffic() if show_traffic else pd.DataFrame()

# ---------------------------------------------------------------------------
# Metric Tiles Row
# ---------------------------------------------------------------------------

st.markdown('<div class="fade-in">', unsafe_allow_html=True)
mcol1, mcol2, mcol3, mcol4, mcol5 = st.columns(5)

with mcol1:
    st.markdown(
        f"""<div class="metric-tile">
            <div class="value">{len(eq_df)}</div>
            <div class="label">EARTHQUAKES (24H)</div>
        </div>""",
        unsafe_allow_html=True,
    )
with mcol2:
    st.markdown(
        f"""<div class="metric-tile">
            <div class="value">{len(sat_df)}</div>
            <div class="label">SATELLITES TRACKED</div>
        </div>""",
        unsafe_allow_html=True,
    )
with mcol3:
    st.markdown(
        f"""<div class="metric-tile">
            <div class="value">{len(ac_df)}</div>
            <div class="label">AIRCRAFT LIVE</div>
        </div>""",
        unsafe_allow_html=True,
    )
with mcol4:
    max_mag = f"{eq_df['magnitude'].max():.1f}" if len(eq_df) > 0 else "—"
    st.markdown(
        f"""<div class="metric-tile">
            <div class="value">{max_mag}</div>
            <div class="label">MAX MAGNITUDE</div>
        </div>""",
        unsafe_allow_html=True,
    )
with mcol5:
    st.markdown(
        f"""<div class="metric-tile">
            <div class="value">{"ON" if enable_detection else "OFF"}</div>
            <div class="label">YOLO DETECTION</div>
        </div>""",
        unsafe_allow_html=True,
    )

st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Main Map — Folium with Overlays
# ---------------------------------------------------------------------------

st.markdown(
    '<div class="panel-card fade-in">'
    '<div class="panel-label">WORLD VIEW EO-01 — GLOBAL SITUATION MAP</div>',
    unsafe_allow_html=True,
)

tab_map, tab_globe, tab_data = st.tabs(
    ["🗺 SITUATION MAP", "🌐 3D GLOBE", "📊 DATA TABLES"]
)

with tab_map:
    # Build Folium map
    m = folium.Map(
        location=[st.session_state.center_lat, st.session_state.center_lon],
        zoom_start=map_zoom,
        tiles="CartoDB dark_matter",
        control_scale=True,
    )

    # Earthquake markers
    if show_earthquakes and len(eq_df) > 0:
        eq_group = folium.FeatureGroup(name="Earthquakes")
        for _, row in eq_df.iterrows():
            folium.CircleMarker(
                location=[row["latitude"], row["longitude"]],
                radius=earthquake_radius(row["magnitude"]),
                color=earthquake_color(row["magnitude"]),
                fill=True,
                fill_opacity=0.7,
                popup=folium.Popup(
                    f"<b style='color:#ff0040'>M{row['magnitude']}</b><br>"
                    f"{row['place']}<br>"
                    f"Depth: {row['depth_km']:.1f} km<br>"
                    f"{row['time']}",
                    max_width=250,
                ),
                tooltip=f"M{row['magnitude']} — {row['place']}",
            ).add_to(eq_group)
        eq_group.add_to(m)

    # Aircraft markers
    if show_aircraft and len(ac_df) > 0:
        ac_group = folium.FeatureGroup(name="Aircraft")
        for _, row in ac_df.iterrows():
            folium.CircleMarker(
                location=[row["latitude"], row["longitude"]],
                radius=3,
                color="#00ffff",
                fill=True,
                fill_color="#00ffff",
                fill_opacity=0.8,
                popup=folium.Popup(
                    f"<b style='color:#00ffff'>{row['callsign']}</b><br>"
                    f"Alt: {row['altitude_m']:.0f}m<br>"
                    f"Speed: {row['velocity_ms']:.0f} m/s<br>"
                    f"Heading: {row['heading']:.0f}°<br>"
                    f"Country: {row['origin_country']}",
                    max_width=200,
                ),
                tooltip=row["callsign"],
            ).add_to(ac_group)
        ac_group.add_to(m)

    # Traffic heatmap
    if show_traffic and len(traffic_df) > 0:
        heat_data = traffic_df[traffic_df["congestion"] == "high"][
            ["latitude", "longitude"]
        ].values.tolist()
        if heat_data:
            HeatMap(
                heat_data,
                radius=15,
                blur=10,
                gradient={0.4: "green", 0.65: "yellow", 1: "red"},
                name="Traffic Congestion",
            ).add_to(m)

    # Satellite ground tracks (first 5 for clarity)
    if show_satellites and len(sat_df) > 0:
        tracks = compute_satellite_ground_tracks(sat_df.head(5))
        sat_group = folium.FeatureGroup(name="Satellite Tracks")
        for track in tracks:
            folium.PolyLine(
                track["path"],
                color="#aa00ff",
                weight=1,
                opacity=0.5,
                dash_array="5 5",
                tooltip=track["name"],
            ).add_to(sat_group)
        sat_group.add_to(m)

    # Layer control
    folium.LayerControl(collapsed=False).add_to(m)

    # Render map
    st_folium(m, width=None, height=500, returned_objects=[])

with tab_globe:
    # Pydeck 3D globe view
    layers = []

    if show_earthquakes and len(eq_df) > 0:
        eq_pdk = eq_df.copy()
        eq_pdk["color"] = eq_pdk["magnitude"].apply(
            lambda mag: [255, 0, 64, 200] if mag >= 5
            else [255, 100, 0, 180] if mag >= 3
            else [255, 170, 0, 150]
        )
        eq_pdk["radius"] = eq_pdk["magnitude"].apply(lambda mag: max(20000, mag * 40000))
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=eq_pdk,
                get_position=["longitude", "latitude"],
                get_radius="radius",
                get_fill_color="color",
                pickable=True,
                auto_highlight=True,
            )
        )

    if show_aircraft and len(ac_df) > 0:
        ac_pdk = ac_df.copy()
        ac_pdk["color"] = [[0, 255, 255, 200]] * len(ac_pdk)
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=ac_pdk,
                get_position=["longitude", "latitude"],
                get_radius=15000,
                get_fill_color=[0, 255, 255, 200],
                pickable=True,
            )
        )

    if show_traffic and len(traffic_df) > 0:
        tr_pdk = traffic_df.copy()
        tr_pdk["color"] = tr_pdk["congestion"].apply(congestion_color)
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=tr_pdk,
                get_position=["longitude", "latitude"],
                get_radius=200,
                get_fill_color="color",
                pickable=True,
            )
        )

    globe_view = pdk.ViewState(
        latitude=st.session_state.center_lat,
        longitude=st.session_state.center_lon,
        zoom=map_zoom - 2,
        pitch=45,
    )

    deck = pdk.Deck(
        layers=layers,
        initial_view_state=globe_view,
        map_style="mapbox://styles/mapbox/dark-v11",
        tooltip={
            "html": "<b>{callsign}{place}</b><br>"
                    "Mag: {magnitude} | Alt: {altitude_m}m | Speed: {speed_mph}mph",
            "style": {
                "backgroundColor": "#000",
                "color": "#0ff",
                "fontFamily": "monospace",
                "fontSize": "12px",
            },
        },
    )
    st.pydeck_chart(deck, height=500)

with tab_data:
    # Raw data tables
    dcol1, dcol2 = st.columns(2)
    with dcol1:
        st.markdown(
            '<div class="panel-label">EARTHQUAKE LOG</div>', unsafe_allow_html=True
        )
        if len(eq_df) > 0:
            st.dataframe(
                eq_df[["magnitude", "place", "depth_km", "time"]].sort_values(
                    "magnitude", ascending=False
                ),
                use_container_width=True,
                height=250,
            )
        else:
            st.info("No earthquake data available.")
    with dcol2:
        st.markdown(
            '<div class="panel-label">AIRCRAFT TRACKING</div>',
            unsafe_allow_html=True,
        )
        if len(ac_df) > 0:
            st.dataframe(
                ac_df[
                    ["callsign", "origin_country", "altitude_m", "velocity_ms", "heading"]
                ],
                use_container_width=True,
                height=250,
            )
        else:
            st.info("No aircraft data available.")

    if len(sat_df) > 0:
        st.markdown(
            '<div class="panel-label">SATELLITE CATALOG</div>',
            unsafe_allow_html=True,
        )
        st.dataframe(
            sat_df[["name", "norad_id", "inclination", "period_min", "eccentricity"]],
            use_container_width=True,
            height=200,
        )

st.markdown("</div>", unsafe_allow_html=True)  # close panel-card

# ---------------------------------------------------------------------------
# Traffic Camera Feeds
# ---------------------------------------------------------------------------

if show_cams:
    st.markdown(
        '<div class="panel-card fade-in">'
        '<div class="panel-label">TRAFFIC SURVEILLANCE — AUSTIN TX '
        f'<span class="pulse-dot"></span> LIVE</div>',
        unsafe_allow_html=True,
    )

    cam_cols = st.columns(3)
    for idx, cam in enumerate(TXDOT_CAM_URLS[:6]):
        with cam_cols[idx % 3]:
            # Fetch or use placeholder
            img = fetch_traffic_cam_image(cam["url"])
            if img is None:
                img = generate_placeholder_cam(label=f"NO SIGNAL — {cam['label']}")

            # Apply imaging mode filter
            img = apply_filter(img, imaging_mode)

            # Run detection if enabled
            det_stats_str = ""
            if enable_detection:
                img, det_stats = run_detection(img, conf_threshold=detection_conf)
                det_stats_str = format_detection_stats(det_stats)

            st.markdown(
                f'<div class="feed-frame">'
                f'<div class="feed-label">{cam["label"]}</div>',
                unsafe_allow_html=True,
            )
            st.image(img, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

            if enable_detection and det_stats_str:
                st.markdown(
                    f'<div class="detection-badge">{det_stats_str}</div>',
                    unsafe_allow_html=True,
                )

    st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Local Zoom — Traffic Flow Detail
# ---------------------------------------------------------------------------

if show_traffic:
    st.markdown(
        '<div class="panel-card fade-in">'
        '<div class="panel-label">TRAFFIC FLOW ANALYSIS — '
        f'{st.session_state.center_lat:.4f}°N, '
        f'{abs(st.session_state.center_lon):.4f}°W</div>',
        unsafe_allow_html=True,
    )

    tcol1, tcol2 = st.columns([2, 1])
    with tcol1:
        if len(traffic_df) > 0:
            traffic_pdk = traffic_df.copy()
            traffic_pdk["color"] = traffic_pdk["congestion"].apply(congestion_color)
            traffic_pdk["elevation"] = traffic_pdk["speed_mph"].apply(
                lambda s: max(10, 70 - s) * 5
            )

            deck_traffic = pdk.Deck(
                layers=[
                    pdk.Layer(
                        "ColumnLayer",
                        data=traffic_pdk,
                        get_position=["longitude", "latitude"],
                        get_elevation="elevation",
                        elevation_scale=10,
                        radius=50,
                        get_fill_color="color",
                        pickable=True,
                        auto_highlight=True,
                    )
                ],
                initial_view_state=pdk.ViewState(
                    latitude=st.session_state.center_lat,
                    longitude=st.session_state.center_lon,
                    zoom=13,
                    pitch=50,
                ),
                map_style="mapbox://styles/mapbox/dark-v11",
                tooltip={
                    "html": "Speed: {speed_mph:.0f} mph<br>Congestion: {congestion}",
                    "style": {
                        "backgroundColor": "#000",
                        "color": "#0f0",
                        "fontFamily": "monospace",
                    },
                },
            )
            st.pydeck_chart(deck_traffic, height=350)
        else:
            st.info("Traffic data not available.")

    with tcol2:
        st.markdown(
            '<div class="panel-label">CONGESTION METRICS</div>',
            unsafe_allow_html=True,
        )
        if len(traffic_df) > 0:
            counts = traffic_df["congestion"].value_counts()
            total = len(traffic_df)
            for level in ["high", "medium", "low"]:
                count = counts.get(level, 0)
                pct = count / total * 100 if total > 0 else 0
                color = {"high": "#ff0040", "medium": "#ffaa00", "low": "#00ff00"}[level]
                st.markdown(
                    f'<div style="color:{color}; font-family: monospace; '
                    f'font-size: 0.8rem; margin: 0.5rem 0;">'
                    f"▮ {level.upper()}: {count} segments ({pct:.0f}%)</div>",
                    unsafe_allow_html=True,
                )
            avg_speed = traffic_df["speed_mph"].mean()
            st.markdown(
                f'<div class="metric-tile" style="margin-top: 1rem;">'
                f'<div class="value">{avg_speed:.0f}</div>'
                f'<div class="label">AVG SPEED (MPH)</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.info("No traffic data.")

    st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Satellite Tracking Detail
# ---------------------------------------------------------------------------

if show_satellites and len(sat_df) > 0:
    st.markdown(
        '<div class="panel-card fade-in">'
        '<div class="panel-label">SATELLITE CONSTELLATION TRACKER — '
        f'{len(sat_df)} OBJECTS</div>',
        unsafe_allow_html=True,
    )

    scol1, scol2 = st.columns([1, 1])
    with scol1:
        import plotly.express as px

        fig = px.scatter(
            sat_df,
            x="period_min",
            y="inclination",
            size="mean_motion",
            color="inclination",
            color_continuous_scale="Viridis",
            hover_name="name",
            hover_data=["norad_id", "eccentricity"],
            title="Orbital Parameters",
        )
        fig.update_layout(
            paper_bgcolor="#000000",
            plot_bgcolor="#0a0a0a",
            font=dict(family="Courier New", color="#00ffff", size=11),
            title_font=dict(color="#00ffff", size=13),
            xaxis=dict(
                gridcolor="rgba(0,255,255,0.1)",
                title="Period (min)",
            ),
            yaxis=dict(
                gridcolor="rgba(0,255,255,0.1)",
                title="Inclination (°)",
            ),
            coloraxis_colorbar=dict(
                tickfont=dict(color="#00ffff"),
                title=dict(text="Incl.", font=dict(color="#00ffff")),
            ),
            margin=dict(l=40, r=20, t=40, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)

    with scol2:
        fig2 = px.histogram(
            sat_df,
            x="inclination",
            nbins=20,
            title="Inclination Distribution",
            color_discrete_sequence=["#00ffff"],
        )
        fig2.update_layout(
            paper_bgcolor="#000000",
            plot_bgcolor="#0a0a0a",
            font=dict(family="Courier New", color="#00ffff", size=11),
            title_font=dict(color="#00ffff", size=13),
            xaxis=dict(gridcolor="rgba(0,255,255,0.1)", title="Inclination (°)"),
            yaxis=dict(gridcolor="rgba(0,255,255,0.1)", title="Count"),
            margin=dict(l=40, r=20, t=40, b=40),
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Roadmap / Future Features
# ---------------------------------------------------------------------------

with st.expander("⬡ ROADMAP — FUTURE CAPABILITIES", expanded=False):
    st.markdown(
        """
        <div style="font-family: monospace; color: #555; font-size: 0.75rem; line-height: 1.8;">
        <span style="color: #ffaa00;">▸ VLM INTEGRATION</span> —
            Natural language queries on visual feeds using CLIP / vision-language models.<br>
        <span style="color: #ffaa00;">▸ WEATHER OVERLAY</span> —
            Real-time temperature, precipitation, and wind data from OpenWeatherMap.<br>
        <span style="color: #ffaa00;">▸ NEWS / EVENTS</span> —
            Breaking news geolocation overlay from NewsAPI or GDELT.<br>
        <span style="color: #ffaa00;">▸ MARITIME AIS</span> —
            Vessel tracking from MarineTraffic or public AIS feeds.<br>
        <span style="color: #ffaa00;">▸ MULTI-SENSOR FUSION</span> —
            Combine EO/IR/SAR feeds into composite intelligence products.<br>
        <span style="color: #ffaa00;">▸ ALERT SYSTEM</span> —
            Configurable alerts for seismic activity, airspace intrusions, anomalies.<br>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Footer / Status Bar
# ---------------------------------------------------------------------------

# Check data source connectivity
source_status = data_source_status()
online_count = sum(1 for v in source_status.values() if v)
total_count = len(source_status)

status_items = []
for name, is_online in source_status.items():
    cls = "status-online" if is_online else "status-offline"
    icon = "●" if is_online else "○"
    status_items.append(f'<span class="{cls}">{icon} {name}</span>')

st.markdown(
    f"""
    <div class="worldview-footer">
        <div class="status-bar">
            <span>DATA SOURCES ONLINE: {online_count}/{total_count}</span>
            <span>{'  |  '.join(status_items)}</span>
            <span>⏱ {get_timestamp()}</span>
        </div>
        <div style="margin-top: 0.3rem; color: #333; font-size: 0.55rem; letter-spacing: 0.2rem;">
            WORLD VIEW v1.0 — OPEN SOURCE INTELLIGENCE DASHBOARD — MIT LICENSE
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Auto-refresh via JavaScript injection
# ---------------------------------------------------------------------------

st.markdown(
    f"""
    <script>
        // Auto-refresh the page every {refresh_interval} seconds
        setTimeout(function() {{
            window.parent.document.querySelector(
                'button[kind="secondary"]'
            )?.click();
        }}, {refresh_interval * 1000});
    </script>
    """,
    unsafe_allow_html=True,
)
