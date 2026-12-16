import math
import requests
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

API = "https://api.openf1.org/v1"
TIMEOUT = 35

st.set_page_config(
    page_title="ApexF1 Incident Intelligence",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp { background: #0b0d12; color: #f3f4f6; }
    [data-testid="stSidebar"] { background: #11151d; }
    .hero {
        padding: 1.2rem 1.4rem; border: 1px solid #303846;
        border-radius: 14px; background: linear-gradient(120deg,#171d29,#10131a);
        margin-bottom: 1rem;
    }
    .eyebrow { color: #ff4b4b; font-weight: 800; letter-spacing: .13em; font-size: .75rem; }
    .muted { color: #a8b0bd; }
    div[data-testid="stMetric"] {
        background: #141a24; border: 1px solid #293241;
        padding: 12px; border-radius: 12px;
    }
    .stButton>button { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)


def api_get(endpoint, params=None):
    """Small, defensive OpenF1 GET wrapper."""
    response = requests.get(
        f"{API}/{endpoint}",
        params=params or {},
        timeout=TIMEOUT,
        headers={"User-Agent": "ApexF1-Incident-Intelligence/1.0"},
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list):
        raise ValueError(f"Unexpected response from OpenF1 {endpoint}: expected a list.")
    return payload


@st.cache_data(ttl=3600, show_spinner=False)
def load_sessions(year):
    return api_get("sessions", {"year": int(year)})


@st.cache_data(ttl=3600, show_spinner=False)
def load_drivers(session_key):
    return api_get("drivers", {"session_key": int(session_key)})


@st.cache_data(ttl=1800, show_spinner=False)
def load_car_data(session_key, driver_number):
    return api_get("car_data", {
        "session_key": int(session_key),
        "driver_number": int(driver_number),
    })


@st.cache_data(ttl=1800, show_spinner=False)
def load_location(session_key, driver_number):
    return api_get("location", {
        "session_key": int(session_key),
        "driver_number": int(driver_number),
    })


@st.cache_data(ttl=1800, show_spinner=False)
def load_race_control(session_key):
    return api_get("race_control", {"session_key": int(session_key)})


def as_frame(records):
    if not records:
        return pd.DataFrame()
    frame = pd.DataFrame(records)
    if "date" in frame.columns:
        frame["date"] = pd.to_datetime(frame["date"], utc=True, errors="coerce")
        frame = frame.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    return frame


def prepare_telemetry(records):
    df = as_frame(records)
    if df.empty or "speed" not in df.columns:
        return pd.DataFrame()
    for col in ["speed", "throttle", "brake", "rpm", "n_gear"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date", "speed"]).sort_values("date").reset_index(drop=True)

    # OpenF1 telemetry is sampled at roughly 3.7 Hz. Use elapsed time rather
    # than assuming every sample arrives at an exact fixed interval.
    lookback = 5
    df["previous_speed"] = df["speed"].shift(lookback)
    df["previous_date"] = df["date"].shift(lookback)
    df["window_seconds"] = (df["date"] - df["previous_date"]).dt.total_seconds()
    df["speed_drop"] = df["previous_speed"] - df["speed"]
    df["drop_rate"] = df["speed_drop"] / df["window_seconds"].replace(0, pd.NA)
    return df


def message_matches_driver(row, driver_number):
    value = row.get("driver_number")
    if pd.notna(value):
        try:
            return int(value) == int(driver_number)
        except (TypeError, ValueError):
            return False
    message = str(row.get("message", "")).upper()
    # A message with no driver_number is only attributed if it explicitly
    # identifies the selected car number.
    return f"CAR {int(driver_number)}" in message or f"CAR #{int(driver_number)}" in message


CRASH_WORDS = (
    "collision", "contact", "crash", "crashed", "hit the wall",
    "into the wall", "barrier", "damage", "damaged", "debris",
    "stopped on track", "stopped at", "retired",
)
SPIN_WORDS = ("spun", "spin", "rotated", "facing the wrong way", "facing wrong way")
OFFTRACK_WORDS = ("off track", "went off", "run wide", "track limits")


def classify_race_control(message):
    msg = str(message).lower()
    if any(word in msg for word in SPIN_WORDS):
        return "Race-control spin report"
    if any(word in msg for word in CRASH_WORDS):
        return "Race-control collision / damage report"
    if any(word in msg for word in OFFTRACK_WORDS):
        return "Race-control off-track report"
    return None


def detect_incidents(telemetry, race_control, driver_number):
    incidents = []
    if telemetry.empty:
        return pd.DataFrame()

    # Build a compact list of relevant race-control reports for this driver.
    reports = []
    rc = as_frame(race_control)
    if not rc.empty and "message" in rc.columns:
        for _, row in rc.iterrows():
            kind = classify_race_control(row.get("message", ""))
            if kind and message_matches_driver(row, driver_number):
                reports.append({
                    "date": row["date"],
                    "kind": kind,
                    "message": str(row.get("message", "")),
                    "lap": row.get("lap_number"),
                })

    # Rule-based telemetry flag: a large speed loss over a short interval
    # while throttle is applied and the brake channel is not active.
    # This is only a spin-like anomaly, never proof of a spin or crash.
    required = {"previous_speed", "window_seconds", "speed_drop", "throttle", "brake"}
    if required.issubset(telemetry.columns):
        candidates = telemetry[
            telemetry["window_seconds"].between(0.65, 2.4)
            & (telemetry["speed_drop"] >= 45)
            & (telemetry["throttle"] >= 20)
            & (telemetry["brake"] == 0)
            & (telemetry["speed"] <= 190)
        ]
        last_event_time = None
        for _, row in candidates.iterrows():
            stamp = row["date"]
            if last_event_time is not None and (stamp - last_event_time).total_seconds() < 8:
                continue
            last_event_time = stamp
            nearby = [
                report for report in reports
                if abs((report["date"] - stamp).total_seconds()) <= 20
            ]
            corroborated_spin = any("spin" in r["kind"].lower() for r in nearby)
            corroborated_crash = any(
                "collision" in r["kind"].lower() for r in nearby
            )
            incidents.append({
                "date": stamp,
                "driver_number": int(driver_number),
                "incident_type": "Possible spin-like telemetry anomaly",
                "classification": "Corroborated" if corroborated_spin else "Unconfirmed",
                "confidence": "Moderate" if corroborated_spin else "Low",
                "speed_before_kmh": round(float(row["previous_speed"]), 1),
                "speed_after_kmh": round(float(row["speed"]), 1),
                "speed_loss_kmh": round(float(row["speed_drop"]), 1),
                "evidence": (
                    f"Speed fell {row['speed_drop']:.0f} km/h over "
                    f"{row['window_seconds']:.1f}s while throttle was "
                    f"{row['throttle']:.0f}% and brake was inactive."
                ),
                "race_control_note": "; ".join(r["message"] for r in nearby) if nearby else "",
                "lap": None,
            })

    # Race-control messages are retained as reported evidence. They are not
    # automatically upgraded to a confirmed physical crash.
    for report in reports:
        near = telemetry.iloc[
            (telemetry["date"] - report["date"]).abs().argsort()[:1]
        ]
        speed_before = speed_after = speed_loss = None
        note = report["message"]
        if not near.empty:
            row = near.iloc[0]
            speed_after = round(float(row["speed"]), 1)
            if pd.notna(row.get("previous_speed")):
                speed_before = round(float(row["previous_speed"]), 1)
                speed_loss = round(float(row["speed_drop"]), 1)
        label = report["kind"]
        incidents.append({
            "date": report["date"],
            "driver_number": int(driver_number),
            "incident_type": label,
            "classification": "Reported by race control",
            "confidence": "Source-reported",
            "speed_before_kmh": speed_before,
            "speed_after_kmh": speed_after,
            "speed_loss_kmh": speed_loss,
            "evidence": note,
            "race_control_note": note,
            "lap": report["lap"],
        })

    if not incidents:
        return pd.DataFrame()

    result = pd.DataFrame(incidents).sort_values("date").reset_index(drop=True)
    # De-duplicate a telemetry flag that is essentially the same event as a
    # nearby race-control report for this driver.
    keep_rows = []
    for _, row in result.iterrows():
        duplicate = False
        for kept in keep_rows:
            delta = abs((row["date"] - kept["date"]).total_seconds())
            same_window = delta <= 8
            if same_window and (
                "Race-control" in str(row["incident_type"])
                or "Race-control" in str(kept["incident_type"])
            ):
                # Preserve the race-control sourced record; merge telemetry detail.
                if "Race-control" in str(row["incident_type"]):
                    if "telemetry anomaly" in str(kept["incident_type"]).lower():
                        row["evidence"] = str(row["evidence"]) + " | Telemetry: " + str(kept["evidence"])
                        keep_rows.remove(kept)
                        keep_rows.append(row)
                    else:
                        duplicate = True
                else:
                    duplicate = True
                break
        if not duplicate:
            keep_rows.append(row)
    return pd.DataFrame(keep_rows).sort_values("date").reset_index(drop=True)


def make_time_label(value):
    if pd.isna(value):
        return "Unknown time"
    return pd.Timestamp(value).strftime("%H:%M:%S UTC")


# ----------------------------- UI ---------------------------------
st.markdown("""
<div class="hero">
  <div class="eyebrow">APEXF1 / INVESTIGATIONS</div>
  <h1 style="margin:.25rem 0 .2rem 0;">Incident Intelligence</h1>
  <div class="muted">Rule-based investigation of spin-like telemetry anomalies and race-control incident reports.</div>
</div>
""", unsafe_allow_html=True)

st.info(
    "Research tool, not an official FIA/F1 system. A telemetry anomaly is a clue, "
    "not proof of a spin or collision. OpenF1 location data does not provide "
    "left/right track placement, so this version does not claim to visually prove a spin."
)

with st.sidebar:
    st.header("Session selection")
    year = st.selectbox("Season", list(range(2026, 2022, -1)), index=0)
    st.caption("OpenF1 historical data is available from 2023 onward.")
    refresh = st.button("Refresh cached data", use_container_width=True)
    if refresh:
        st.cache_data.clear()
        st.rerun()

try:
    sessions = load_sessions(year)
except Exception as exc:
    st.error(f"Could not load sessions from OpenF1: {exc}")
    st.stop()

if not sessions:
    st.warning(f"No OpenF1 sessions were returned for {year}. Try another season.")
    st.stop()

sessions_df = pd.DataFrame(sessions)
sessions_df["date_start"] = pd.to_datetime(sessions_df.get("date_start"), utc=True, errors="coerce")
sessions_df = sessions_df.sort_values("date_start", ascending=False).reset_index(drop=True)

def session_label(row):
    parts = [
        str(row.get("meeting_name", "Unknown event")),
        str(row.get("session_name", "Unknown session")),
    ]
    if pd.notna(row.get("date_start")):
        parts.append(pd.Timestamp(row["date_start"]).strftime("%Y-%m-%d"))
    return " • ".join(parts)

session_labels = [session_label(row) for _, row in sessions_df.iterrows()]
selected_label = st.sidebar.selectbox("Grand Prix / session", session_labels)
session_row = sessions_df.iloc[session_labels.index(selected_label)]
session_key = int(session_row["session_key"])

try:
    drivers = load_drivers(session_key)
except Exception as exc:
    st.error(f"Could not load driver list: {exc}")
    st.stop()

if not drivers:
    st.warning("OpenF1 did not return a driver list for this session.")
    st.stop()

drivers_df = pd.DataFrame(drivers)
drivers_df = drivers_df.sort_values("driver_number")
driver_options = {}
for _, row in drivers_df.iterrows():
    number = int(row["driver_number"])
    name = row.get("full_name") or row.get("broadcast_name") or f"Driver {number}"
    acronym = row.get("name_acronym", "")
    team = row.get("team_name", "")
    driver_options[f"{number} • {acronym} • {name} ({team})"] = number

selected_driver_label = st.sidebar.selectbox("Driver", list(driver_options.keys()))
driver_number = driver_options[selected_driver_label]
driver_info = drivers_df[drivers_df["driver_number"].astype(int) == driver_number].iloc[0]
driver_name = driver_info.get("full_name") or driver_info.get("broadcast_name") or f"Car {driver_number}"

with st.spinner("Fetching selected driver's OpenF1 data..."):
    try:
        raw_car = load_car_data(session_key, driver_number)
        raw_rc = load_race_control(session_key)
        raw_location = load_location(session_key, driver_number)
    except Exception as exc:
        st.error(f"OpenF1 request failed: {exc}")
        st.caption("Try refreshing later. OpenF1 is an independent service and may occasionally be unavailable.")
        st.stop()

telemetry = prepare_telemetry(raw_car)
incidents = detect_incidents(telemetry, raw_rc, driver_number)
location = as_frame(raw_location)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Telemetry samples", f"{len(telemetry):,}")
c2.metric("Incident findings", f"{len(incidents):,}")
c3.metric("Race-control reports", f"{sum('Race-control' in str(x) for x in incidents.get('incident_type', [])):,}")
c4.metric("Location samples", f"{len(location):,}")

st.caption(
    f"**{session_row.get('meeting_name', 'Selected event')}** · "
    f"{session_row.get('session_name', 'Session')} · "
    f"**{driver_name}** · Car {driver_number} · Session key {session_key}"
)

tab_overview, tab_incidents, tab_telemetry, tab_method = st.tabs([
    "Overview", "Incident findings", "Telemetry", "Detection rules"
])

with tab_overview:
    st.subheader("Investigation summary")
    if incidents.empty:
        st.success("No incidents matched the current rules for this driver and session.")
        st.write("This does not prove that no incident occurred. The available feeds may not contain a report or a detectable telemetry signature.")
    else:
        type_counts = incidents["incident_type"].value_counts().rename_axis("Finding").reset_index(name="Count")
        left, right = st.columns([1, 1])
        with left:
            st.plotly_chart(
                px.bar(type_counts, x="Finding", y="Count", title="Findings by category"),
                use_container_width=True,
            )
        with right:
            confidence_counts = incidents["confidence"].value_counts().rename_axis("Evidence level").reset_index(name="Count")
            st.plotly_chart(
                px.pie(confidence_counts, names="Evidence level", values="Count", title="Evidence classification", hole=.45),
                use_container_width=True,
            )
        st.dataframe(
            incidents[["date", "incident_type", "confidence", "evidence"]].assign(
                date=lambda x: x["date"].dt.strftime("%Y-%m-%d %H:%M:%S UTC")
            ),
            use_container_width=True,
            hide_index=True,
        )

with tab_incidents:
    st.subheader("Incident findings")
    if incidents.empty:
        st.info("No matching findings yet. Try another driver or session.")
    else:
        display = incidents.copy()
        display["time_utc"] = display["date"].apply(make_time_label)
        display["lap"] = display["lap"].fillna("—")
        st.dataframe(
            display[["time_utc", "incident_type", "classification", "confidence", "lap", "speed_loss_kmh", "evidence"]],
            use_container_width=True,
            hide_index=True,
        )
        choices = list(range(len(incidents)))
        selected_incident = st.selectbox(
            "Inspect a finding",
            choices,
            format_func=lambda i: (
                f"{make_time_label(incidents.iloc[i]['date'])} — "
                f"{incidents.iloc[i]['incident_type']}"
            ),
        )
        item = incidents.iloc[selected_incident]
        st.markdown("#### Finding details")
        st.write(f"**Type:** {item['incident_type']}")
        st.write(f"**Evidence classification:** {item['classification']}")
        st.write(f"**Confidence:** {item['confidence']}")
        st.write(f"**Explanation:** {item['evidence']}")
        if item.get("race_control_note"):
            st.write(f"**Race-control context:** {item['race_control_note']}")
        if pd.notna(item["speed_loss_kmh"]):
            st.write(
                f"**Nearest telemetry comparison:** {item['speed_before_kmh']} km/h → "
                f"{item['speed_after_kmh']} km/h "
                f"(change: {item['speed_loss_kmh']} km/h)."
            )
        else:
            st.caption("No nearby speed comparison was available for this report.")

        if not telemetry.empty:
            event_time = item["date"]
            window = telemetry[
                telemetry["date"].between(
                    event_time - pd.Timedelta(seconds=12),
                    event_time + pd.Timedelta(seconds=12),
                )
            ]
            if not window.empty:
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=window["date"], y=window["speed"],
                    mode="lines", name="Speed (km/h)",
                ))
                fig.add_vline(x=event_time, line_dash="dash", line_color="#ff4b4b")
                fig.update_layout(
                    title="Speed around selected finding",
                    xaxis_title="Time (UTC)",
                    yaxis_title="Speed (km/h)",
                    template="plotly_dark",
                )
                st.plotly_chart(fig, use_container_width=True)

        csv = incidents.drop(columns=[], errors="ignore").copy()
        csv["date"] = csv["date"].astype(str)
        st.download_button(
            "Download incident findings (CSV)",
            csv.to_csv(index=False).encode("utf-8"),
            file_name=f"apexf1_incidents_{session_key}_{driver_number}.csv",
            mime="text/csv",
        )

with tab_telemetry:
    st.subheader("Driver telemetry")
    if telemetry.empty:
        st.warning("No car telemetry was returned for this driver/session.")
    else:
        chart = go.Figure()
        chart.add_trace(go.Scatter(
            x=telemetry["date"], y=telemetry["speed"],
            name="Speed (km/h)", mode="lines",
        ))
        chart.update_layout(
            title="Speed trace",
            xaxis_title="Time (UTC)",
            yaxis_title="Speed (km/h)",
            template="plotly_dark",
        )
        st.plotly_chart(chart, use_container_width=True)

        available = [c for c in ["throttle", "brake", "rpm", "n_gear"] if c in telemetry.columns]
        if available:
            metric = st.selectbox("Additional telemetry channel", available)
            st.plotly_chart(
                px.line(telemetry, x="date", y=metric, title=f"{metric.replace('_', ' ').title()} trace"),
                use_container_width=True,
            )

        st.download_button(
            "Download selected driver telemetry (CSV)",
            telemetry.to_csv(index=False).encode("utf-8"),
            file_name=f"apexf1_telemetry_{session_key}_{driver_number}.csv",
            mime="text/csv",
        )

    if not location.empty:
        with st.expander("Available location samples"):
            st.caption("OpenF1 coordinates are approximate and do not show lateral placement across the track.")
            if {"x", "y"}.issubset(location.columns):
                st.plotly_chart(
                    px.scatter(location, x="x", y="y", title="Approximate recorded car coordinates"),
                    use_container_width=True,
                )
            st.dataframe(location.head(1000), use_container_width=True, hide_index=True)
    else:
        st.caption("No location samples were returned for this session/driver. The incident rules do not depend on location data.")

with tab_method:
    st.subheader("How the current rules work")
    st.markdown("""
**Rule A — spin-like telemetry anomaly**

- Looks for a speed loss of at least 45 km/h across a short sample window.
- Requires throttle at or above 20%, brake channel inactive, and resulting speed at or below 190 km/h.
- This creates a *possible spin-like anomaly*, not a confirmed spin.

**Rule B — race-control report**

- Reads messages from OpenF1 race control.
- Searches for wording related to spins, contact, collision, damage, debris, stopping or going off track.
- Attributes a report to the selected driver only when the API identifies that driver or the message explicitly names their car.

**Corroboration**

- A telemetry anomaly near a driver-specific race-control message can be marked corroborated.
- A race-control message remains a report, not proof of a specific physical mechanism.
- The app does not infer blame, fault, intent or driver skill.

**Known limitations**

- OpenF1 telemetry is sampled at approximately 3.7 Hz, so very brief events can be missed.
- Location data is approximate and lacks left/right track placement.
- Not every incident is described in race-control messages.
- Thresholds are initial research rules and will need validation against reviewed examples.
""")
    st.markdown("**Data provider:** [OpenF1 documentation](https://openf1.org/docs/) · [OpenF1 website](https://openf1.org/)")

st.divider()
st.caption(
    "ApexF1 Incident Intelligence · Independent fan research project · "
    "Data supplied by OpenF1. Not affiliated with Formula 1, FIA or any F1 team."
)
