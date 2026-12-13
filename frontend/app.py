from __future__ import annotations

import base64
import os
from datetime import date, timedelta

import pandas as pd
import requests
import streamlit as st

API = os.getenv("LIGHTSHIFT_API_URL", "http://localhost:8000").rstrip("/")
st.set_page_config(page_title="LightShift | Industrial Vision", page_icon="🔎", layout="wide", initial_sidebar_state="expanded")


def get(path, **params):
    try:
        response = requests.get(f"{API}{path}", params=params, timeout=10)
        response.raise_for_status(); return response.json()
    except Exception as exc:
        st.error(f"API unavailable: {exc}"); return None


def post_file(path, uploaded, data):
    try:
        response = requests.post(f"{API}{path}", files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)}, data=data, timeout=180)
        response.raise_for_status(); return response.json()
    except Exception as exc:
        st.error(f"Request failed: {exc}"); return None


def css():
    st.markdown("""<style>
    .stApp {background:#f4f7fb;color:#0f172a;font-family:Inter,'Segoe UI',sans-serif}
    [data-testid="stSidebar"] {background:#0f172a} [data-testid="stSidebar"] * {color:#e2e8f0}
    .ls-brand {font:700 22px 'Segoe UI',sans-serif;color:#fff;margin:0 0 4px}
    .ls-sub {font-size:11px;letter-spacing:1.5px;color:#93c5fd;text-transform:uppercase;margin-bottom:24px}
    .ls-header {font:700 30px 'Segoe UI',sans-serif;color:#0f172a;margin:0}
    .ls-caption {color:#64748b;margin:3px 0 24px}
    .ls-card {background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:18px 20px;box-shadow:0 2px 8px #0f172a0a}
    .ls-label {font-size:12px;letter-spacing:.6px;text-transform:uppercase;color:#64748b}
    .ls-value {font:700 26px 'Segoe UI',sans-serif;color:#0f172a;margin-top:7px}
    .ls-status {display:inline-block;border-radius:999px;background:#dcfce7;color:#166534;padding:5px 10px;font-size:12px;font-weight:700}
    div[data-testid="stMetric"] {background:#fff;padding:16px;border:1px solid #e2e8f0;border-radius:12px}
    </style>""", unsafe_allow_html=True)


def header(title, subtitle):
    st.markdown(f'<div class="ls-header">{title}</div><div class="ls-caption">{subtitle}</div>', unsafe_allow_html=True)


def image_controls(metadata, *, multiple=False):
    categories = metadata.get("categories", ["bottle", "grid", "toothbrush"])
    methods = metadata.get("methods", ["Vanilla"])
    family = st.selectbox("Photometric family", ["None", *metadata.get("transformations", {}).keys()])
    factor = None
    if family != "None":
        factor = st.selectbox("Lighting factor", metadata["transformations"][family])
    condition = st.radio("Image condition", ["reference", "acquired_shift"], horizontal=True,
                         captions=["Apply a synthetic change if selected", "Already captured under this lighting"])
    synthetic = st.checkbox("Apply selected synthetic transformation", disabled=condition == "acquired_shift")
    category = st.selectbox("Category", categories, format_func=str.title)
    method = st.selectbox("Method", methods)
    upload = st.file_uploader("Upload PNG, JPG or JPEG", type=["png", "jpg", "jpeg"], max_upload_size=12)
    return upload, category, method, family, factor, condition, synthetic


def prediction_view(result, source):
    if not result: return
    st.session_state["last_prediction"] = result
    cols = st.columns([1, 1, 1, 1])
    cols[0].metric("Anomaly score", f"{result['score']:.4f}")
    cols[1].metric("Decision threshold", "∞" if result.get("threshold_is_infinite") else f"{result['threshold']:.4f}")
    cols[2].metric("Decision", result["decision"])
    cols[3].metric("Inference", f"{result['inference_ms']:.1f} ms")
    st.caption("The anomaly score is a distance score, not a probability of defect. Decision uses score > threshold.")
    c1,c2,c3=st.columns(3)
    for col,key,title in [(c1,"transformed_png","Inspected image"),(c2,"heatmap_png","Anomaly heatmap"),(c3,"overlay_png","Overlay")]:
        if result.get(key): col.image(base64.b64decode(result[key]), caption=title, use_container_width=True)
    st.caption("Heatmap scale is fixed across methods and images: blue = 0, red = 5 nearest-neighbour patch distance.")
    st.download_button("Download inspection JSON", pd.Series(result).to_json(indent=2), "lightshift-inspection.json", "application/json")
    for key,label in [("transformed_png","inspected-image.png"),("heatmap_png","heatmap.png"),("overlay_png","overlay.png")]:
        st.download_button(f"Download {label}",base64.b64decode(result[key]),label,"image/png",key=f"download-{key}-{result['prediction_id']}")


def page_overview(meta):
    header("Overview", "Operational status and verified LightShift-PatchCore results")
    health=get("/health"); metrics=get("/metrics")
    if not health or not metrics: return
    status=health["ml_engine"]
    st.markdown(f"<span class='ls-status'>API {health['api'].upper()} · ENGINE {status['engine'].replace('_',' ').upper()}</span>",unsafe_allow_html=True)
    svc=st.columns(3); svc[0].caption("API · online"); svc[1].caption(f"PatchCore · {status['engine'].replace('_',' ')}"); svc[2].caption(f"MLflow · {health['mlflow']['status']}")
    if not status["weights_available"]: st.warning("ResNet18 pretrained weights are unavailable locally. Inference remains disabled until the verified weights file is installed.")
    st.subheader("Live operational metrics · production requests")
    a,b,c,d,e=st.columns(5)
    a.metric("Inspections",metrics["inspection_count"]); b.metric("Anomalies",metrics["anomaly_count"])
    c.metric("Alert rate", "—" if metrics["alert_rate"] is None else f"{metrics['alert_rate']:.1%}")
    d.metric("Mean latency", "—" if metrics["mean_latency_ms"] is None else f"{metrics['mean_latency_ms']:.1f} ms")
    e.metric("P95 latency", "—" if metrics["p95_latency_ms"] is None else f"{metrics['p95_latency_ms']:.1f} ms")
    st.caption("Alert rate counts deployed inspections classified as anomalous. It is not an FPR without verified ground truth labels.")
    st.subheader("Historical scientific comparison · all lighting conditions")
    exp=get("/experiments")
    if exp and exp.get("rows"):
        df=pd.DataFrame(exp["rows"]); st.caption(f"Source: results/{exp['provenance']} — reported scientific evaluation, distinct from live metrics.")
        st.dataframe(df,use_container_width=True,hide_index=True)
    st.subheader("Architecture")
    st.code("Upload image → FastAPI → frozen ResNet-18 Layer2/Layer3 → PatchCore memory bank → optional B2 alignment → image score + heatmap → fixed or conformal threshold → SQLite telemetry")
    st.write("Categories: Bottle · Grid · Toothbrush")


def page_detection(meta):
    header("Anomaly Detection", "Inspect one industrial image using the selected scientific method")
    upload,cat,method,family,factor,condition,synthetic=image_controls(meta)
    use_dataset=st.checkbox("Choose a dataset image for demonstration")
    demo=None
    if use_dataset:
        split=st.selectbox("Dataset split",["test","train"])
        try:
            items=requests.get(f"{API}/demo-images",params={"category":cat,"split":split,"limit":300},timeout=15).json()["items"]
            if items:
                selected=st.selectbox("Dataset image",items,format_func=lambda x:f"{x['name']} · {x['defect_type']}")
                demo=requests.get(f"{API}/demo-image",params={"image_id":selected["id"]},timeout=15).json()
                st.image(base64.b64decode(demo["image_png"]),caption=f"Demonstration sample · {demo['label']}",width=420)
                if demo.get("ground_truth_png"):
                    st.image(base64.b64decode(demo["ground_truth_png"]),caption="Ground truth mask (demonstration only)",width=420)
            else: st.info("No dataset image is available for this selection.")
        except Exception as exc: st.warning(f"Dataset samples unavailable: {exc}")
    if upload:
        st.image(upload,caption="Original uploaded image",width=420)
        if st.button("Run inspection",type="primary"):
            result=post_file("/predict",upload,{"category":cat,"method":method,"lighting_family":family if family!="None" else "",
                "lighting_factor":factor if factor is not None else "","input_condition":condition,"apply_synthetic":synthetic,"source_mode":"production"})
            prediction_view(result,upload)
    elif demo:
        if st.button("Inspect dataset demonstration",type="primary"):
            from io import BytesIO
            class DemoUpload:
                name=demo["image_id"].split("/")[-1]; type="image/png"
                def getvalue(self): return base64.b64decode(demo["image_png"])
            result=post_file("/predict",DemoUpload(),{"category":cat,"method":method,"lighting_family":family if family!="None" else "",
                "lighting_factor":factor if factor is not None else "","input_condition":condition,"apply_synthetic":synthetic,"source_mode":"demo"})
            prediction_view(result,DemoUpload())
            if demo.get("ground_truth_png"): st.image(base64.b64decode(demo["ground_truth_png"]),caption="Ground truth mask · demo sample",width=360)
    else: st.info("Upload an image or choose a dataset sample, then run an inspection.")


def page_comparison(meta):
    header("Model Comparison", "Run selected methods on the same image and photometric condition")
    upload,cat,_,family,factor,condition,synthetic=image_controls(meta)
    methods=st.multiselect("Methods to compare",meta["methods"],default=["Vanilla","Vanilla+B2-A+B3"])
    if upload and st.button("Compare selected methods",type="primary"):
        files={"file":(upload.name,upload.getvalue(),upload.type)}
        data={"category":cat,"methods":__import__("json").dumps(methods),"lighting_family":family if family!="None" else "",
              "lighting_factor":factor if factor is not None else "","input_condition":condition,"apply_synthetic":synthetic}
        try:
            response=requests.post(f"{API}/compare",files=files,data=data,timeout=300); response.raise_for_status(); results=response.json()["methods"]
            st.dataframe(pd.DataFrame([{k:r.get(k) for k in ["method","score","threshold","decision","inference_ms"]} for r in results]),use_container_width=True,hide_index=True)
            cols=st.columns(len(results)+1); cols[0].markdown("**Inspected image**"); cols[0].image(upload.getvalue(),use_container_width=True)
            for col,r in zip(cols[1:],results):
                col.markdown(f"**{r['method']} · {r['decision']}** · {r['score']:.4f}")
                col.image(base64.b64decode(r["overlay_png"]),use_container_width=True)
        except Exception as exc: st.error(str(exc))


def page_calibration(meta):
    header("Conformal Calibration", "Stage a deployment threshold from normal images under one target condition")
    st.warning("Calibration requires representative normal samples. The finite-sample guarantee assumes exchangeability under the same condition and does not cover ongoing distribution drift.")
    cat=st.selectbox("Category",meta["categories"],format_func=str.title,key="cal-cat")
    method=st.selectbox("Method",[m for m in meta["methods"] if "+B3" in m],key="cal-method")
    family=st.selectbox("Photometric family",list(meta["transformations"].keys()),key="cal-family")
    factor=st.selectbox("Lighting factor",meta["transformations"][family],key="cal-factor")
    alpha=st.number_input("Risk alpha",min_value=.001,max_value=.5,value=.05,step=.01,format="%.3f")
    files=st.file_uploader("Independent normal calibration images",type=["png","jpg","jpeg"],accept_multiple_files=True,max_upload_size=12)
    variant={"Vanilla+B2-A+B3":"b2_a","Vanilla+B2-B+B3":"b2_b","Vanilla+B2-C+B3":"b2_c"}.get(method)
    alignment_files=None
    if variant in {"b2_a","b2_c"}:
        alignment_files=st.file_uploader("Separate normal B2 alignment lot (must not overlap B3 images)",type=["png","jpg","jpeg"],accept_multiple_files=True,max_upload_size=12,key="alignment-lot")
        st.caption("B2-A/C estimate target feature alignment on this independent lot. B2-B adapts per image and does not need this lot.")
    if files and st.button("Calculate and stage calibration",type="primary",disabled=bool(variant in {"b2_a","b2_c"} and len(alignment_files or [])<2)):
        data={"category":cat,"method":method,"lighting_family":family,"lighting_factor":factor,"alpha":alpha}
        multipart=[("files",(f.name,f.getvalue(),f.type)) for f in files]
        if alignment_files:
            multipart.extend(("alignment_files",(f.name,f.getvalue(),f.type)) for f in alignment_files)
        try:
            response=requests.post(f"{API}/calibrate",files=multipart,data=data,timeout=600); response.raise_for_status()
            result=response.json(); st.session_state["staged_calibration"]=result; st.success("Calibration staged for review; not activated.")
            st.json(result)
            st.caption(f"Conformal rank: {result['rank']} of {result['n']} · threshold: {'infinity' if result['threshold_is_infinite'] else result['threshold']}")
            st.caption(f"B2 alignment lot: {result['alignment_image_count']} images · calibration lot: {result['n']} independent images.")
            if result["threshold_is_infinite"]: st.warning("This sample size yields an infinite threshold at the selected alpha.")
            import plotly.express as px
            hist=px.histogram(x=result["score_values"],nbins=min(20,max(5,len(result["score_values"]))),labels={"x":"Normal calibration anomaly score"},title="Calibration score distribution")
            st.plotly_chart(hist,use_container_width=True)
        except Exception as exc: st.error(str(exc))
    staged=st.session_state.get("staged_calibration")
    if staged and st.button("Activate staged calibration"):
        try:
            r=requests.post(f"{API}/calibrations/{staged['calibration_id']}/activate",timeout=15); r.raise_for_status(); st.success("Calibration activated for its deployment scope.")
        except Exception as exc: st.error(str(exc))
    hist=get("/calibrations",category=cat)
    if hist: st.subheader("Calibration history"); st.dataframe(pd.DataFrame(hist.get("deployment",[])),use_container_width=True,hide_index=True)


def page_monitoring(meta):
    header("Monitoring & Drift", "Track production scores, alerts, latency and score-distribution changes")
    metrics=get("/metrics")
    f1,f2,f3=st.columns(3)
    since=f1.date_input("From date",value=date.today()-timedelta(days=30))
    cat=f2.selectbox("Category",["All",*meta["categories"]],format_func=lambda x:x.title() if x!="All" else x)
    method=f3.selectbox("Method",["All",*meta["methods"]])
    params={"limit":500,"source_mode":"production","since":since.isoformat()}
    if cat!="All": params["category"]=cat
    if method!="All": params["method"]=method
    history=get("/history",**params)
    if st.button("Refresh monitoring data"): st.rerun()
    if metrics:
        cols=st.columns(5)
        for c,label,key in zip(cols,["Requests","Errors","Alert rate","Median latency","P95 latency"],["inspection_count","error_count","alert_rate","median_latency_ms","p95_latency_ms"]):
            value=metrics[key]; c.metric(label,"—" if value is None else (f"{value:.1%}" if key=="alert_rate" else f"{value:.1f} ms" if "latency" in key else value))
    if history and history["items"]:
        df=pd.DataFrame(history["items"]); df["created_at"]=pd.to_datetime(df["created_at"],errors="coerce")
        st.subheader("Recent production scores"); st.line_chart(df.sort_values("created_at").set_index("created_at")["score"])
        st.subheader("Recent requests"); st.dataframe(df,use_container_width=True,hide_index=True)
        cat=st.selectbox("Drift category",meta["categories"],format_func=str.title)
        method=st.selectbox("Drift method",meta["methods"])
        if st.button("Evaluate score drift"):
            result=get("/monitoring/drift",category=cat,method=method,limit=100)
            if result: st.json(result)
    else: st.info("Drift analysis needs at least five production inspection scores for a selected category and method.")
    try:
        content=requests.get(f"{API}/history/export.csv",params={"source_mode":"production"},timeout=15).content
        st.download_button("Export production history CSV",content,"inspection-history.csv","text/csv")
    except Exception as exc: st.caption(f"CSV export unavailable: {exc}")


def page_experiments():
    header("Experiments & Results", "Repository-backed scientific results with their original evaluation scope")
    scope=st.selectbox("Result set",["eight_methods","b3","legacy"],format_func=lambda x:{"eight_methods":"Eight methods","b3":"Vanilla + B3","legacy":"Historical baseline / B2"}[x])
    category=st.selectbox("Category detail",["All","bottle","grid","toothbrush"],format_func=lambda x:x.title() if x!="All" else x)
    detail=st.selectbox("Experimental view",["summary","family","severity","condition","latency","budget"])
    query={"scope":scope,"detail":detail}
    if category!="All": query["category"]=category
    result=get("/experiments",**query)
    if not result: return
    st.caption(f"Source: results/{result['provenance']} · Historical results are not new deployment runs.")
    df=pd.DataFrame(result["rows"])
    if "method" in df: chosen=st.multiselect("Methods",sorted(df.method.dropna().unique()),default=sorted(df.method.dropna().unique())); df=df[df.method.isin(chosen)]
    if "category" in df: chosen_cat=st.multiselect("Categories",sorted(df.category.dropna().unique()),default=sorted(df.category.dropna().unique())); df=df[df.category.isin(chosen_cat)]
    numeric=[c for c in df.select_dtypes(include="number").columns if c not in {"n_category_condition_rows","n_image_condition"}]
    if numeric:
        metric=st.selectbox("Metric",numeric,index=numeric.index("image_auroc") if "image_auroc" in numeric else 0)
        if "method" in df:
            try:
                import plotly.express as px
                st.plotly_chart(px.bar(df,x="method",y=metric,color="category" if "category" in df else None,barmode="group"),use_container_width=True)
            except ImportError: st.bar_chart(df.set_index("method")[[metric]])
    st.dataframe(df,use_container_width=True,hide_index=True)


def page_history(meta):
    header("Inspection History", "Search and export operational inspections; production and demo runs remain separate")
    cols=st.columns(4); cat=cols[0].selectbox("Category",["All",*meta["categories"]]); method=cols[1].selectbox("Method",["All",*meta["methods"]]); decision=cols[2].selectbox("Decision",["All","Normal","Anomaly"]); source=cols[3].selectbox("Source",["All","production","demo"])
    params={"limit":2000}; params.update({k:v for k,v in [("category",cat),("method",method),("decision",decision),("source_mode",source)] if v!="All"})
    result=get("/history",**params)
    if result:
        df=pd.DataFrame(result["items"]); query=st.text_input("Search prediction ID or calibration version")
        if query and not df.empty: df=df[df.astype(str).apply(lambda col:col.str.contains(query,case=False,na=False)).any(axis=1)]
        st.dataframe(df,use_container_width=True,hide_index=True)
        st.download_button("Download filtered history",df.to_csv(index=False),"lightshift-history.csv","text/csv")
        if not df.empty:
            chosen=st.selectbox("Inspection to label",df.prediction_id.tolist())
            anomaly=st.checkbox("Verified label: anomalous")
            if st.button("Save verified label"):
                try:
                    r=requests.patch(f"{API}/history/{chosen}/label",json={"is_anomaly":anomaly},timeout=10); r.raise_for_status(); st.success("Verified label saved.")
                except Exception as exc: st.error(str(exc))


def main():
    css(); metadata=get("/metadata") or {"categories":["bottle","grid","toothbrush"],"methods":["Vanilla"],"transformations":{}}
    with st.sidebar:
        st.markdown("<div class='ls-brand'>◈ LightShift</div><div class='ls-sub'>Industrial Vision</div>",unsafe_allow_html=True)
        page=st.radio("NAVIGATION",["Overview","Anomaly Detection","Model Comparison","Conformal Calibration","Monitoring & Drift","Experiments & Results","Inspection History"],label_visibility="collapsed")
        st.divider(); st.caption("ENSA Berrechid · Computer Vision")
    routes={"Overview":lambda:page_overview(metadata),"Anomaly Detection":lambda:page_detection(metadata),"Model Comparison":lambda:page_comparison(metadata),
            "Conformal Calibration":lambda:page_calibration(metadata),"Monitoring & Drift":lambda:page_monitoring(metadata),
            "Experiments & Results":page_experiments,"Inspection History":lambda:page_history(metadata)}
    routes[page]()


if __name__ == "__main__": main()
