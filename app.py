"""RoadSafe Streamlit app, styled after the Google Stitch design."""
import json
from datetime import date, time
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
AGG = BASE / "data" / "processed" / "aggregates"
OUT = BASE / "outputs"
NAVY, AMBER, SLATE, LINE = "#0F2942", "#D97706", "#475569", "#E2E8F0"
SEV = {1: "#2563EB", 2: "#EA580C", 3: "#16A34A", 4: "#DC2626"}
IMPACT = {1: "Low", 2: "Moderate", 3: "Significant", 4: "Severe"}
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

st.set_page_config(page_title="RoadSafe", page_icon="🚦", layout="wide")
st.html(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wght@600;700&family=Reddit+Sans:wght@400;600&family=Spline+Sans+Mono:wght@500;600&display=swap');
.stApp {{background:#F5F7FA; color:{NAVY};}}
.stApp p, .stApp label, .stApp input, .stApp td, .stApp th {{font-family:'Reddit Sans',sans-serif;}}
.stApp h1, .stApp h2, .stApp h3 {{font-family:'Archivo',sans-serif; color:{NAVY}; letter-spacing:-.25px;}}
.stApp h1 {{font-size:28px; padding-bottom:0;}}  .stApp h3 {{font-size:16px; padding-bottom:0;}}
.block-container {{max-width:1440px; padding-top:3.5rem;}}
[data-testid="stSidebar"] {{background:#fff; border-right:1px solid {LINE};}}
[class*="st-key-card"] {{background:#fff; border:1px solid {LINE}; border-radius:10px; padding:20px;
  box-shadow:0 1px 2px rgba(15,41,66,.04);}}
.st-key-active {{background:#FEF3C7; border-radius:6px;}}
.note, .warn {{border-radius:8px; padding:10px 14px; font-size:14px;}}
.note {{background:#E9F1FF; border:1px solid #C7DBFA;}}
.warn {{background:#FFFBEB; border:1px solid #F5C97A; color:#78350F;}}
.big {{font-family:'Spline Sans Mono',monospace; font-size:28px; font-weight:600; line-height:1.4;}}
.sub {{font-size:12px; color:{SLATE};}}
table.rs {{width:100%; border-collapse:collapse; font-size:13px;}}
table.rs th, table.rs td {{border:1px solid {LINE}; padding:8px; text-align:right;
  font-variant-numeric:tabular-nums;}}
table.rs th {{background:#F8FAFC;}}  table.rs th:first-child, table.rs td:first-child {{text-align:left;}}
</style>""")

@st.cache_data
def table(path):
    return pd.read_csv(path)

@st.cache_resource
def load_model():
    schema = json.loads((BASE / "models" / "feature_schema.json").read_text())
    return joblib.load(BASE / "models" / "model.joblib"), schema

def card(name):
    return st.container(key=f"card_{name}")

def heading(title, unit):
    st.subheader(title)
    st.caption(unit)

def show(chart, height=260):
    st.altair_chart(chart.properties(height=height, background="#FFFFFF"), width="stretch")

def html_table(header, rows):
    cells = lambda tag, row: "".join(f"<{tag}>{v}</{tag}>" for v in row)
    body = "".join(f"<tr>{cells('td', r)}</tr>" for r in rows)
    st.html(f"<table class='rs'><tr>{cells('th', header)}</tr>{body}</table>")

def severity_scale():
    return alt.Color("Severity:N", scale=alt.Scale(domain=list(SEV), range=list(SEV.values())),
                     legend=alt.Legend(orient="top", title="Severity"))

def dashboard():
    time_data = table(AGG / "time.csv")
    title, f1, f2 = st.columns([3, 1, 1], vertical_alignment="bottom")
    title.title("Analytics Dashboard")
    title.caption("Smart Traffic Accident Analytics and Traffic-Impact Severity Prediction Using Big Data")
    state = f1.selectbox("State", ["All states"] + sorted(time_data["state"].unique()))
    year = f2.selectbox("Year", ["All years"] + sorted(time_data["year"].unique(), reverse=True))

    def load(name):
        df = table(AGG / f"{name}.csv")
        if state != "All states":
            df = df[df["state"] == state]
        if year != "All years":
            df = df[df["year"] == year]
        return df

    st.html("<div class='note'>Counts are reported incidents, not accident risk. "
            "2023 covers January to March only.</div>")
    t = load("time")
    if t.empty:
        st.info("No records match these filters. Choose another state or year.")
        return
    total = t["count"].sum()
    first, last = t["year"].min(), t["year"].max()
    quality = OUT / "data_quality.json"
    note = "Cleaned with PySpark"
    if quality.exists():
        q = json.loads(quality.read_text())
        note = f"From {q['raw_rows']:,} raw records ({q['duplicates_removed']:,} duplicates removed)"
    kpis = [("Cleaned incident records", f"{total:,}", note),
            ("Observation period", f"{first}–{last}" if first != last else f"{first}",
             "Dataset runs February 2016 to March 2023"),
            ("Geographic coverage", f"{t['state'].nunique()} states", "US reporting jurisdictions")]
    for column, (i, (label, value, sub)) in zip(st.columns(3), enumerate(kpis)):
        with column, card(f"kpi{i}"):
            st.html(f"<div>{label}</div><div class='big'>{value}</div><div class='sub'>{sub}</div>")

    left, right = st.columns([3, 2])
    with left, card("hour"):
        heading("Reported incidents by hour of day", "Reports, local time")
        hourly = t.groupby("hour", as_index=False)["count"].sum()
        base = alt.Chart(hourly).encode(x=alt.X("hour:Q", title="Hour"),
                                        y=alt.Y("count:Q", title="Reports", axis=alt.Axis(format="~s")),
                                        tooltip=["hour", alt.Tooltip("count:Q", format=",")])
        show(base.mark_area(color=NAVY, opacity=.08) + base.mark_line(color=NAVY, point=True))
    with right, card("severity"):
        heading("Traffic-impact severity distribution", "Impact on traffic, not injury")
        by_class = t.groupby("Severity")["count"].sum()
        parts = "".join(f"<div style='width:{by_class.get(k, 0) / total:.2%};background:{c}'></div>"
                        for k, c in SEV.items())
        legend = "".join(
            f"<div style='display:flex;justify-content:space-between;padding:7px 0;border-bottom:1px solid {LINE}'>"
            f"<span><b style='color:{c}'>{k}</b>&nbsp; {IMPACT[k]} traffic impact</span>"
            f"<b>{by_class.get(k, 0) / total:.1%}</b></div>" for k, c in SEV.items())
        st.html(f"<div style='display:flex;height:22px;border-radius:6px;overflow:hidden'>{parts}</div>{legend}")

    with card("heat"):
        heading("Weekday by hour heatmap", "Number of reports")
        grid = t.groupby(["weekday", "hour"], as_index=False)["count"].sum()
        grid["day"] = grid["weekday"].map(dict(enumerate(DAYS)))
        show(alt.Chart(grid).mark_rect(stroke="#fff").encode(
            x=alt.X("hour:O", title="Hour", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("day:O", sort=DAYS, title=None),
            color=alt.Color("count:Q", title="Reports",
                            scale=alt.Scale(range=["#EFF6FF", "#94A3B8", NAVY, AMBER])),
            tooltip=["day", "hour", alt.Tooltip("count:Q", format=",")]))

    left, right = st.columns([2, 3])
    with left, card("states"):
        heading("Top reporting states", "Reports")
        top = t.groupby("state", as_index=False)["count"].sum().nlargest(5, "count")
        show(alt.Chart(top).mark_bar(color=NAVY).encode(
            x=alt.X("count:Q", title=None, axis=alt.Axis(format="~s")),
            y=alt.Y("state:N", sort="-x", title=None),
            tooltip=["state", alt.Tooltip("count:Q", format=",")]))
    with right, card("weather"):
        heading("Severity share by weather condition", "Share of reports in each weather group")
        w = load("weather").groupby(["weather", "Severity"], as_index=False)["count"].sum()
        show(alt.Chart(w).mark_bar().encode(
            x=alt.X("count:Q", stack="normalize", title=None, axis=alt.Axis(format="%")),
            y=alt.Y("weather:N", title=None), color=severity_scale(), order="Severity:Q",
            tooltip=["weather", "Severity", alt.Tooltip("count:Q", format=",")]))

    with st.expander("More charts: month, city and road features"):
        a, b, c = st.columns(3)
        a.caption("Reports by month")
        a.bar_chart(load("month").groupby("month")["count"].sum(), color=NAVY)
        b.caption("Top 10 cities")
        city = load("city")
        city = city.assign(place=city["city"] + ", " + city["state"])
        b.bar_chart(city.groupby("place")["count"].sum().nlargest(10), color=NAVY, horizontal=True)
        c.caption("Reports near road features")
        road = load("road")
        names = ["junction", "crossing", "traffic_signal", "stop", "railway"]
        c.bar_chart(pd.Series({n: road.loc[road[n] == 1, "count"].sum() for n in names}), color=NAVY)

def prediction():
    model, schema = load_model()
    st.title("Severity Prediction")
    st.caption(f"Estimate traffic-impact severity (1–4) with the {schema['best_model']} prototype, "
               f"trained on {schema['training_rows']:,} sampled records (2020–2021).")
    st.html("<div class='warn'><b>Academic prototype.</b> The model has limited minority-class detection. "
            "See Model Evaluation. Not for emergency or operational use.</div>")
    v = st.session_state.get("form_version", 0)
    reset = lambda: st.session_state.update(form_version=v + 1)
    pick = lambda options, value: options.index(value) if value in options else 0
    left, right = st.columns([3, 2])
    with left, card("inputs"), st.form("incident", border=False):
        heading("Incident and environmental inputs",
                "State is required. Numeric fields can be left as Unknown.")
        state = st.selectbox("State *", schema["states"], index=None,
                             placeholder="Select a state", key=f"state{v}")
        a, b = st.columns(2)
        day = a.date_input("Date", date(2023, 3, 1), key=f"date{v}")
        clock = b.time_input("Local time", time(17, 0), key=f"time{v}")
        weather = a.selectbox("Weather", schema["weather"], pick(schema["weather"], "Unknown"), key=f"w{v}")
        daylight = b.selectbox("Day / night", schema["daylight"], pick(schema["daylight"], "Day"), key=f"d{v}")
        temperature = a.number_input("Temperature (°F)", -80.0, 134.0, None, placeholder="Unknown", key=f"t{v}")
        humidity = b.number_input("Humidity (%)", 0.0, 100.0, None, placeholder="Unknown", key=f"h{v}")
        visibility = a.number_input("Visibility (miles)", 0.0, 150.0, None, placeholder="Unknown", key=f"vis{v}")
        st.caption("Road features")
        c1, c2, c3 = st.columns(3)
        junction = c1.checkbox("Junction", key=f"j{v}")
        crossing = c2.checkbox("Crossing", key=f"c{v}")
        signal = c3.checkbox("Traffic signal", key=f"s{v}")
        b1, b2 = st.columns(2)
        b1.form_submit_button("Reset form", on_click=reset, width="stretch")
        submitted = b2.form_submit_button("Predict severity", type="primary", width="stretch")

    result, scores = None, {}
    if submitted and state is not None:
        number = lambda x: np.nan if x is None else x
        row = pd.DataFrame([{
            "state": state, "weather": weather, "daylight": daylight, "hour": clock.hour,
            "weekday": day.weekday(), "month": day.month, "temperature": number(temperature),
            "humidity": number(humidity), "visibility": number(visibility),
            "junction": int(junction), "crossing": int(crossing), "traffic_signal": int(signal),
        }])[schema["features"]]
        result = int(model.predict(row)[0])
        scores = dict(zip(model.classes_, model.predict_proba(row)[0]))
    with right, card("result"):
        heading("Prediction result", "Estimated severity and model class scores")
        if submitted and state is None:
            st.error("Choose a state, then press Predict severity.")
        color = SEV.get(result, SLATE)
        label = f"{IMPACT[result]} traffic impact" if result else "Fill in the form and press Predict severity"
        st.html(f"<div style='border:1px solid {LINE};border-left:6px solid {color};border-radius:8px;padding:14px'>"
                f"<div class='big' style='color:{color}'>{result or '—'}</div><div class='sub'>{label}</div></div>")
        bars = ""
        for k, c in SEV.items():
            score = scores.get(k)
            text, width = (f"{score:.1%}", score) if score is not None else ("—", 0)
            bars += (f"<div style='display:flex;justify-content:space-between;margin-top:14px'>"
                     f"<span>Severity {k}</span><b>{text}</b></div>"
                     f"<div style='background:{LINE};height:8px;border-radius:4px'>"
                     f"<div style='background:{c};height:8px;border-radius:4px;width:{width:.1%}'></div></div>")
        st.html(bars)
        st.caption("Scores are not calibrated probabilities. The model uses a natural training sample with class weights.")

@st.cache_data
def confusion():
    path = BASE / "data" / "processed" / "test.parquet"
    if not path.exists():
        return None
    model, schema = load_model()
    test = pd.read_parquet(path)
    return pd.crosstab(test["Severity"], model.predict(test[schema["features"]])) \
        .reindex(index=list(SEV), columns=list(SEV), fill_value=0)

def evaluation():
    _, schema = load_model()
    st.title("Model Evaluation")
    st.caption(f"{schema['best_model']}, trained on {schema['training_rows']:,} sampled records "
               "(2020–2021), validated on 2022 and tested on 2023.")
    valid = table(OUT / "validation_results.csv")
    test = table(OUT / "test_results.csv")
    per_class = table(OUT / "per_class.csv").set_index("severity")

    left, right = st.columns([3, 2])
    with left, card("compare"):
        heading("Baseline and model comparison", "Scores from 0 to 1")
        rows = []
        for split, frame in [("2022 validation", valid), ("2023 test", test)]:
            for name in ["Majority baseline", schema["best_model"]]:
                r = frame[frame["model"] == name].iloc[0]
                weighted = f"{r['weighted_f1']:.3f}" if "weighted_f1" in frame else "—"
                rows.append([split, name, f"{r['accuracy']:.3f}", f"{r['macro_f1']:.3f}", weighted])
        html_table(["Split", "Model", "Accuracy", "Macro F1", "Weighted F1"], rows)
    with right, card("sev4"):
        heading("Severity 4 on the 2023 test", "Class-level precision and recall")
        a, b = st.columns(2)
        a.html(f"<div>Precision</div><div class='big'>{per_class.loc[4, 'precision']:.1%}</div>")
        b.html(f"<div>Recall</div><div class='big'>{per_class.loc[4, 'recall']:.1%}</div>")
        st.html("<div class='warn'>Compare the model with the majority baseline; minority classes remain difficult to detect.</div>")

    left, right = st.columns([3, 2])
    with left, card("matrix"):
        heading("Confusion matrix, 2023 test", "Record counts: true rows by predicted columns")
        matrix = confusion()
        if matrix is None:
            st.image(str(OUT / "confusion_matrix.png"))
        else:
            peak = matrix.to_numpy().max() or 1
            body = ""
            for true, row in matrix.iterrows():
                if row.sum() == 0:
                    body += f"<tr><td>True {true}</td><td colspan='4' style='text-align:center'>Absent in 2023</td></tr>"
                    continue
                body += f"<tr><td>True {true}</td>" + "".join(
                    f"<td style='background:rgba(217,119,6,{0.05 + 0.5 * n / peak:.2f})'>{n:,}</td>"
                    for n in row) + "</tr>"
            head = "".join(f"<th>Pred {k}</th>" for k in SEV)
            st.html(f"<table class='rs'><tr><th></th>{head}</tr>{body}</table>")
    with right, card("importance"):
        heading("Permutation feature importance", "Drop in macro F1 when a feature is shuffled")
        imp = table(OUT / "feature_importance.csv")
        show(alt.Chart(imp).mark_bar(color=NAVY).encode(
            x=alt.X("macro_f1_drop:Q", title=None),
            y=alt.Y("feature:N", sort="-x", title=None),
            tooltip=["feature", alt.Tooltip("macro_f1_drop:Q", format=".4f")]), 300)

    with card("limits"):
        heading("Limitations", "Read the scores with these in mind")
        for column, (head, text) in zip(st.columns(3), [
                ("Changing class mix", "Proportions shift across years. Classes 1 and 3 are absent in the "
                 "2023 test set, so four-class macro F1 cannot exceed 0.5."),
                ("Missing weather", "About half of weather readings were recorded after the incident "
                 "started and were discarded."),
                ("Association is not cause", "Importance reflects reporting patterns, not the causes "
                 "of severe traffic impact.")]):
            column.markdown(f"**{head}**")
            column.write(text)

pages = [st.Page(dashboard, title="Analytics Dashboard", icon=":material/monitoring:", default=True),
         st.Page(prediction, title="Severity Prediction", icon=":material/query_stats:"),
         st.Page(evaluation, title="Model Evaluation", icon=":material/fact_check:")]
current = st.navigation(pages, position="hidden")
with st.sidebar:
    st.html("<div style='font:700 20px Archivo,sans-serif'>🚦 RoadSafe</div>"
            "<div class='sub'>Big Data Traffic Analytics</div>")
    for number, page in enumerate(pages):
        with st.container(key="active" if page.title == current.title else f"nav{number}"):
            st.page_link(page)
    st.divider()
    st.caption("US Accidents, February 2016 to March 2023. Cleaned with PySpark.")
current.run()
