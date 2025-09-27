
"""hifinal_full.py
Merged complete Streamlit app: original features + requested enhancements.
Run: streamlit run hifinal_full.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import io
from dateutil import parser
from datetime import datetime, timedelta
import math
import tempfile
import zipfile
from PIL import Image, ImageDraw, ImageFont
import os

# Optional libs (graceful fallbacks)
try:
    import openai
    OPENAI_AVAILABLE = True
except Exception:
    openai = None
    OPENAI_AVAILABLE = False

try:
    import reportlab
    from reportlab.pdfgen import canvas as rcanvas
    from reportlab.lib.pagesizes import A4, landscape
    REPORTLAB_AVAILABLE = True
except Exception:
    REPORTLAB_AVAILABLE = False

try:
    import docx
    from docx import Document
    DOCX_AVAILABLE = True
except Exception:
    DOCX_AVAILABLE = False

# Plotly kaleido for image export
try:
    import plotly.io as pio
    _ = pio.kaleido
    KALEIDO = True
except Exception:
    KALEIDO = False

st.set_page_config(page_title="Talha - AI Data Analyst (Full)", layout="wide")
st.title("Talha - AI Data Analyst (Full)")

# ---------- Sidebar / Settings ----------
st.sidebar.header("Preferences & Settings")
openai_key_input = st.sidebar.text_input("OpenAI API Key (optional)", type="password")
st.sidebar.subheader("Cleaning options")
fill_numeric = st.sidebar.selectbox("Numeric missing fill", ["median", "mean", "zero", "leave_blank"]) 
fill_categorical = st.sidebar.selectbox("Categorical missing fill", ["mode", "UNKNOWN", "leave_blank"])
dup_action = st.sidebar.selectbox("Duplicate rows", ["remove", "keep"])
outlier_handling = st.sidebar.selectbox("Outlier handling", ["flag_only", "remove_outliers", "do_nothing"])
date_parse_mode = st.sidebar.selectbox("Date parse preference", ["auto", "dayfirst", "monthfirst"])
st.sidebar.markdown("---")
st.sidebar.subheader("Display mode")
view_mode = st.sidebar.radio("Mode:", ["EDA", "Dashboard", "Both"])
st.sidebar.markdown("---")
st.sidebar.caption("Privacy: If you enable OpenAI, a compact dataset summary may be sent to OpenAI. Do not upload sensitive PII.")


# ---------- Helpers ----------
def read_file(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    return pd.read_excel(uploaded_file)

def try_parse_dates(series, dayfirst=False):
    try:
        s = series.dropna().astype(str).head(300).tolist()
    except Exception:
        return series, False
    if not s:
        return series, False
    if not any(any(ch.isdigit() for ch in v) for v in s):
        return series, False
    def _parse(x):
        try:
            return parser.parse(str(x), dayfirst=dayfirst, fuzzy=True)
        except Exception:
            return pd.NaT
    parsed = series.apply(lambda x: _parse(x) if pd.notna(x) else pd.NaT)
    if parsed.notna().sum() >= max(1, int(len(series.dropna()) * 0.3)):
        return parsed, True
    return series, False

def coerce_numeric(series):
    cleaned = series.astype(str).str.replace(r'[$  ]', '', regex=True).str.replace(',', '', regex=True)
    coerced = pd.to_numeric(cleaned.replace('nan', np.nan), errors='coerce')
    if coerced.notna().sum() >= max(1, int(len(series.dropna()) * 0.6)):
        return coerced, True
    return series, False

def flag_outliers_iqr(series):
    if series.dtype.kind not in 'bifc':
        return pd.Series([False] * len(series))
    q1 = series.quantile(0.25); q3 = series.quantile(0.75); iqr = q3 - q1
    low = q1 - 1.5 * iqr; high = q3 + 1.5 * iqr
    return (series < low) | (series > high)

def safe_plotly_chart(fig, prefix="chart"):
    try:
        key = f"{prefix}_{abs(hash(str(fig.to_plotly_json()))) % (10**9)}"
    except Exception:
        key = f"{prefix}_{np.random.randint(1,10**9)}"
    st.plotly_chart(fig, use_container_width=True, key=key)

def simple_forecast(series, months=6):
    s = series.dropna().astype(float)
    if len(s) < 2:
        return None
    pct = s.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    if len(pct) == 0:
        return None
    median_pct = pct.median()
    last = s.iloc[-1]
    forecast = []
    date = s.index[-1]
    for i in range(1, months+1):
        date = date + pd.DateOffset(months=1)
        last = last * (1 + median_pct)
        forecast.append((date, last))
    return pd.Series(data=[v for (_, v) in forecast], index=[d for (d, _) in forecast])

# PowerBI-like figure generator (keeps original logic)
def generate_powerbi_figures(df_local):
    figs = []
    try:
        date_cols = [c for c in df_local.columns if np.issubdtype(df_local[c].dtype, np.datetime64)]
        num_cols = df_local.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = df_local.select_dtypes(include=['object','category']).columns.tolist()

        # KPI figure (simple)
        kpi_fig = go.Figure()
        kpi_text = []
        if num_cols:
            for c in num_cols[:4]:
                kpi_text.append(f"{c}: {df_local[c].sum():,.0f}")
        else:
            kpi_text.append("No numeric columns available")
        kpi_fig.add_annotation(text="<br>".join(kpi_text), x=0.5, y=0.5, showarrow=False, font_size=14)
        kpi_fig.update_layout(height=200, margin=dict(t=20,b=20,l=20,r=20))
        figs.append(kpi_fig)

        # Bar
        if cat_cols and num_cols:
            bar_data = df_local.groupby(cat_cols[0])[num_cols[0]].sum().reset_index().nlargest(10, num_cols[0])
            figs.append(px.bar(bar_data, x=cat_cols[0], y=num_cols[0], title=f"Top {cat_cols[0]} by {num_cols[0]}"))
        else:
            figs.append(go.Figure().add_annotation(text="Bar - insufficient columns", x=0.5, y=0.5, showarrow=False))

        # Pie
        if cat_cols and num_cols:
            pie_data = df_local.groupby(cat_cols[0])[num_cols[0]].sum().reset_index()
            figs.append(px.pie(pie_data, names=cat_cols[0], values=num_cols[0], title=f"{num_cols[0]} distribution by {cat_cols[0]}"))
        else:
            figs.append(go.Figure().add_annotation(text="Pie - insufficient columns", x=0.5, y=0.5, showarrow=False))

        # Time series
        if date_cols and num_cols:
            ts = df_local.groupby(pd.Grouper(key=date_cols[0], freq='M'))[num_cols[0]].sum().reset_index()
            figs.append(px.line(ts, x=date_cols[0], y=num_cols[0], title=f"{num_cols[0]} Over Time"))
        else:
            figs.append(go.Figure().add_annotation(text="Time series - insufficient columns", x=0.5, y=0.5, showarrow=False))

        # Area
        if date_cols and num_cols and cat_cols:
            top_cats = df_local[cat_cols[0]].dropna().unique()[:5]
            area_df = df_local[df_local[cat_cols[0]].isin(top_cats)].groupby([pd.Grouper(key=date_cols[0], freq='M'), cat_cols[0]])[num_cols[0]].sum().reset_index()
            figs.append(px.area(area_df, x=date_cols[0], y=num_cols[0], color=cat_cols[0], title="Cumulative area by category"))
        else:
            figs.append(go.Figure().add_annotation(text="Area - insufficient columns", x=0.5, y=0.5, showarrow=False))

        # Scatter
        if len(num_cols) >= 2:
            x = num_cols[0]; y = num_cols[1]
            size_col = num_cols[2] if len(num_cols) > 2 else None
            figs.append(px.scatter(df_local, x=x, y=y, size=size_col, title=f"Scatter: {x} vs {y}", hover_data=cat_cols))
        else:
            figs.append(go.Figure().add_annotation(text="Scatter - need 2 numeric columns", x=0.5, y=0.5, showarrow=False))

        # Treemap
        if len(cat_cols) >= 2 and num_cols:
            path = [cat_cols[0], cat_cols[1]]
            treemap = df_local.groupby(path)[num_cols[0]].sum().reset_index()
            figs.append(px.treemap(treemap, path=path, values=num_cols[0], title="Treemap (drillable)"))
        else:
            figs.append(go.Figure().add_annotation(text="Treemap - insufficient categorical cols", x=0.5, y=0.5, showarrow=False))

    except Exception as e:
        st.error("Error generating PowerBI figures: " + str(e))
    return figs

def fig_to_png_bytes(fig):
    try:
        if KALEIDO:
            img_bytes = fig.to_image(format='png')
            return img_bytes
    except Exception:
        pass
    try:
        buf = io.BytesIO()
        fig.write_image(buf, format='png')
        return buf.getvalue()
    except Exception:
        pass
    return None

def export_charts_zip(figs, out_path):
    with zipfile.ZipFile(out_path, 'w') as zf:
        for i, f in enumerate(figs, 1):
            b = fig_to_png_bytes(f)
            if not b:
                continue
            zf.writestr(f"chart_{i}.png", b)
    return out_path

def export_figs_as_pdf(figs, out_path, title="PowerBI Report"):
    pngs = []
    for f in figs:
        try:
            b = fig_to_png_bytes(f)
            if b:
                pngs.append(b)
        except Exception:
            continue
    if not pngs:
        raise RuntimeError("No PNG images available to write to PDF.")

    if REPORTLAB_AVAILABLE:
        c = rcanvas.Canvas(out_path, pagesize=landscape(A4))
        w, h = landscape(A4)
        for b in pngs:
            try:
                tmp = io.BytesIO(b)
                img = Image.open(tmp)
                img_w, img_h = img.size
                ratio = min(w / img_w, h / img_h) * 0.95
                new_w = img_w * ratio; new_h = img_h * ratio
                tmp2 = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
                img.save(tmp2.name, format='PNG')
                c.drawImage(tmp2.name, (w-new_w)/2, (h-new_h)/2, width=new_w, height=new_h)
                c.showPage()
            except Exception:
                continue
        c.save()
        return out_path
    else:
        pil_images = []
        for b in pngs:
            try:
                im = Image.open(io.BytesIO(b)).convert('RGB')
                pil_images.append(im)
            except Exception:
                continue
        if not pil_images:
            raise RuntimeError("Could not prepare images for PDF export.")
        pil_images[0].save(out_path, save_all=True, append_images=pil_images[1:])
        return out_path

# ------------------ Upload / Data management ------------------
st.sidebar.header("Data Management")
uploaded = st.sidebar.file_uploader("Upload CSV / Excel file", type=["csv", "xlsx", "xls"], key="main_upload")
pasted = st.sidebar.text_area("Or paste CSV data here (optional)", height=120)
replace_btn = st.sidebar.button("Replace dataset (use uploaded/pasted)")
append_btn = st.sidebar.button("Append dataset")

if 'df_current' not in st.session_state:
    st.session_state['df_current'] = None
    st.session_state['df_raw'] = None

def load_from_sources(uploaded_file, pasted_csv):
    if uploaded_file is not None:
        try:
            df_new = read_file(uploaded_file)
            return df_new
        except Exception as e:
            st.sidebar.error("Error reading uploaded file: " + str(e))
    if pasted_csv and pasted_csv.strip():
        try:
            df_new = pd.read_csv(io.StringIO(pasted_csv))
            return df_new
        except Exception as e:
            st.sidebar.error("Error parsing pasted CSV: " + str(e))
    return None

if replace_btn:
    dfn = load_from_sources(uploaded, pasted)
    if dfn is not None:
        st.session_state['df_current'] = dfn.copy()
        st.session_state['df_raw'] = dfn.copy()
        st.success("Dataset replaced.")
    else:
        st.sidebar.warning("No valid upload or pasted data to replace with.")

if append_btn:
    dfn = load_from_sources(uploaded, pasted)
    if dfn is not None:
        if st.session_state['df_current'] is None:
            st.session_state['df_current'] = dfn.copy()
            st.session_state['df_raw'] = dfn.copy()
        else:
            try:
                st.session_state['df_current'] = pd.concat([st.session_state['df_current'], dfn], ignore_index=True)
                st.session_state['df_raw'] = pd.concat([st.session_state['df_raw'], dfn], ignore_index=True)
                st.success("Data appended to current dataset.")
            except Exception as e:
                st.sidebar.error("Could not append: " + str(e))
    else:
        st.sidebar.warning("No valid upload or pasted data to append.")

# Initial load if available
if st.session_state['df_current'] is None:
    if uploaded is not None:
        try:
            df0 = read_file(uploaded)
            st.session_state['df_current'] = df0.copy()
            st.session_state['df_raw'] = df0.copy()
        except Exception as e:
            st.error("Error reading initial upload: " + str(e))
            st.stop()
    elif pasted and pasted.strip():
        try:
            df0 = pd.read_csv(io.StringIO(pasted))
            st.session_state['df_current'] = df0.copy()
            st.session_state['df_raw'] = df0.copy()
        except Exception as e:
            st.error("Error parsing pasted CSV: " + str(e))
            st.stop()

if st.session_state['df_current'] is None:
    st.info("Upload a CSV/XLSX file or paste CSV data to begin. Optionally generate a sample dataset below.")
    if st.button("Generate sample dataset (120 rows)"):
        sample = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=120),
            "region": np.random.choice(["North","South","East","West"], size=120),
            "product": np.random.choice(["Alpha","Beta","Gamma","Delta"], size=120),
            "sales": np.random.randint(50, 10000, size=120),
            "cost": np.random.randint(10, 9000, size=120),
            "quantity": np.random.randint(1, 500, size=120),
            "channel": np.random.choice(["Online","Retail","Partner"], size=120),
        })
        st.session_state['df_current'] = sample.copy()
        st.session_state['df_raw'] = sample.copy()
        st.download_button("Download sample.csv", sample.to_csv(index=False), "sample.csv", "text/csv")
    st.stop()

# Alias
df_raw = st.session_state['df_raw']
df = st.session_state['df_current'].copy()

# ---------- Cleaning pipeline ----------
st.markdown("## Auto-cleaning & transformations (preview)")
audit = []

# Trim whitespace
for c in df.select_dtypes(include=['object']).columns:
    before = df[c].astype(str).head(3).tolist()
    df[c] = df[c].astype(str).str.strip().replace({'nan': None})
    after = df[c].astype(str).head(3).tolist()
    if before != after:
        audit.append({"column": c, "action": "trim_strings", "note": "trimmed whitespace"})
# Coerce numeric
for c in df.columns:
    if df[c].dtype == object:
        coerced, did = coerce_numeric(df[c])
        if did:
            df[c] = coerced
            audit.append({"column": c, "action": "coerce_numeric", "note": "coerced numeric-like strings"})
# Parse dates
dayfirst = (date_parse_mode == "dayfirst")
for c in df.columns:
    if df[c].dtype == object:
        parsed, did = try_parse_dates(df[c], dayfirst=dayfirst)
        if did:
            df[c] = parsed
            audit.append({"column": c, "action": "parse_dates", "note": f"parsed dates (dayfirst={dayfirst})"})
# Duplicates
pre_rows = len(df)
if dup_action == "remove":
    df = df.drop_duplicates().reset_index(drop=True)
    removed = pre_rows - len(df)
    if removed > 0:
        audit.append({"column": None, "action": "drop_duplicates", "note": f"removed {removed} duplicate rows"})
# Missing fills
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
filled_num = {}
for c in num_cols:
    miss = int(df[c].isna().sum())
    if miss > 0:
        if fill_numeric == "median":
            v = df[c].median()
            df[c] = df[c].fillna(v)
            filled_num[c] = ("median", float(v))
        elif fill_numeric == "mean":
            v = df[c].mean()
            df[c] = df[c].fillna(v)
            filled_num[c] = ("mean", float(v))
        elif fill_numeric == "zero":
            df[c] = df[c].fillna(0)
            filled_num[c] = ("zero", 0)
if filled_num:
    for k, v in filled_num.items():
        audit.append({"column": k, "action": "fill_numeric", "note": f"{v[0]}={v[1]}"})
# Categorical fills
cat_cols = df.select_dtypes(include=['object','category']).columns.tolist()
filled_cat = {}
for c in cat_cols:
    miss = int(df[c].isna().sum())
    if miss > 0:
        if fill_categorical == "mode":
            top = df[c].mode(dropna=True)
            if len(top) > 0:
                df[c] = df[c].fillna(top[0])
                filled_cat[c] = str(top[0])
        else:
            df[c] = df[c].fillna(fill_categorical)
            filled_cat[c] = fill_categorical
if filled_cat:
    for k, v in filled_cat.items():
        audit.append({"column": k, "action": "fill_categorical", "note": f"filled with {v}"})
# Outlier handling
if outlier_handling != "do_nothing":
    for c in num_cols:
        try:
            flags = flag_outliers_iqr(df[c])
            total_flags = int(flags.sum())
            if total_flags > 0:
                if outlier_handling == "flag_only":
                    df[f"{c}_outlier_flag"] = flags
                    audit.append({"column": c, "action": "flag_outliers", "note": f"{total_flags} flagged"})
                elif outlier_handling == "remove_outliers":
                    before = len(df)
                    df = df[~flags].reset_index(drop=True)
                    removed = before - len(df)
                    audit.append({"column": c, "action": "remove_outliers", "note": f"removed {removed} rows"})
        except Exception:
            continue

st.subheader("Cleaned data (preview)")
st.dataframe(df.head(10))

st.subheader("Audit log (automated actions)")
if audit:
    st.table(pd.DataFrame(audit))
else:
    st.write("No automated actions recorded.")

# ---------- EDA ----------
if view_mode in ["EDA", "Both"]:
    st.markdown("## Exploratory Data Analysis (EDA)")
    st.write("Rows:", len(df), "Columns:", len(df.columns))
    if num_cols:
        st.subheader("Numeric summary")
        st.dataframe(df[num_cols].describe().T)
    if len(num_cols) > 1:
        st.subheader("Correlation matrix")
        corr = df[num_cols].corr()
        try:
            st.dataframe(corr.style.background_gradient(axis=None), use_container_width=True)
        except Exception:
            st.dataframe(corr, use_container_width=True)
    date_cols = [c for c in df.columns if np.issubdtype(df[c].dtype, np.datetime64)]
    if date_cols and num_cols:
        st.subheader("Auto time-series")
        date_col = date_cols[0]
        y_col = num_cols[0]
        ts = df.groupby(pd.Grouper(key=date_col, freq='M'))[y_col].sum().reset_index()
        fig_ts = px.line(ts, x=date_col, y=y_col, title=f"Monthly {y_col}")
        safe_plotly_chart(fig_ts, prefix=f"eda_ts_{y_col}")
    # Custom chart builder
    st.markdown("### Custom chart builder")
    x_col = st.selectbox("X column (categorical/date)", options=df.columns, index=0, key="custom_x")
    y_choices = [c for c in df.columns if c in num_cols]
    y_col = st.selectbox("Y column (numeric)", options=y_choices, index=0 if y_choices else None, key="custom_y")
    agg_func = st.selectbox("Aggregation", ["sum", "mean", "count"], index=0, key="custom_agg")
    if x_col and y_col:
        try:
            if np.issubdtype(df[x_col].dtype, np.datetime64):
                ddf = df.groupby(pd.Grouper(key=x_col, freq='M'))[y_col].agg(agg_func).reset_index()
                fig3 = px.line(ddf, x=x_col, y=y_col, title=f"{y_col} {agg_func} over time")
                safe_plotly_chart(fig3, prefix=f"custom_line_{y_col}")
            else:
                if agg_func == "count":
                    ddf = df.groupby(x_col)[y_col].count().reset_index().nlargest(30, y_col)
                else:
                    ddf = df.groupby(x_col)[y_col].agg(agg_func).reset_index().nlargest(30, y_col)
                fig3 = px.bar(ddf, x=x_col, y=y_col, title=f"{y_col} by {x_col} ({agg_func})", text_auto=True)
                safe_plotly_chart(fig3, prefix=f"custom_bar_{x_col}_{y_col}")
        except Exception as e:
            st.warning("Could not build custom chart: " + str(e))



# ------------------ Forecasting (Smarter options) ------------------
st.markdown("## 🔮 Forecasting")
forecast_df = None
# Choose date and numeric columns for forecasting
date_columns = [c for c in df.columns if np.issubdtype(df[c].dtype, np.datetime64)]
num_columns = df.select_dtypes(include=[np.number]).columns.tolist()

if date_columns and num_columns:
    fc_date = st.selectbox("Select date column for forecasting", options=date_columns, index=0, key="fc_date")
    fc_target = st.selectbox("Select numeric target to forecast", options=num_columns, index=0, key="fc_target")
    fc_months = st.slider("Forecast horizon (months)", min_value=1, max_value=36, value=6)
    fc_method = st.selectbox("Forecast method", options=["Simple Growth", "ARIMA (statsmodels)", "Prophet (Prophet)"], index=0)

    # Prepare time series
    try:
        ts_full = df[[fc_date, fc_target]].dropna().copy()
        ts_full = ts_full.sort_values(by=fc_date)
        ts_full = ts_full.groupby(pd.Grouper(key=fc_date, freq='M'))[fc_target].sum().reset_index()
        ts_full = ts_full.rename(columns={fc_date: "ds", fc_target: "y"})
        ts_full.index = pd.to_datetime(ts_full['ds'])
    except Exception as e:
        st.error("Could not prepare time series: " + str(e))
        ts_full = None

    if ts_full is not None and len(ts_full) >= 3:
        if st.button("Run forecast"):
            method_used = fc_method
            try:
                if fc_method == "Simple Growth":
                    # median pct change extrapolation
                    pct = ts_full['y'].pct_change().replace([np.inf, -np.inf], np.nan).dropna()
                    median_pct = pct.median()
                    last = ts_full['y'].iloc[-1]
                    last_date = ts_full.index[-1]
                    rows = []
                    for i in range(1, fc_months+1):
                        last_date = last_date + pd.DateOffset(months=1)
                        last = last * (1 + median_pct)
                        rows.append({"ds": last_date, "y": last})
                    forecast_df = pd.DataFrame(rows)
                    forecast_df['ds'] = pd.to_datetime(forecast_df['ds'])
                elif fc_method.startswith("ARIMA"):
                    try:
                        from statsmodels.tsa.arima.model import ARIMA
                        model = ARIMA(ts_full['y'], order=(1,1,1))
                        res = model.fit()
                        pred = res.get_forecast(steps=fc_months)
                        pred_mean = pred.predicted_mean
                        pred_index = pd.date_range(start=ts_full.index[-1] + pd.DateOffset(months=1), periods=fc_months, freq='M')
                        forecast_df = pd.DataFrame({"ds": pred_index, "y": pred_mean.values})
                    except Exception as e:
                        st.warning("ARIMA failed or statsmodels not installed/fails. Falling back to Simple Growth. (" + str(e) + ")")
                        # fallback to simple growth
                        pct = ts_full['y'].pct_change().replace([np.inf, -np.inf], np.nan).dropna()
                        median_pct = pct.median()
                        last = ts_full['y'].iloc[-1]
                        last_date = ts_full.index[-1]
                        rows = []
                        for i in range(1, fc_months+1):
                            last_date = last_date + pd.DateOffset(months=1)
                            last = last * (1 + median_pct)
                            rows.append({"ds": last_date, "y": last})
                        forecast_df = pd.DataFrame(rows)
                        forecast_df['ds'] = pd.to_datetime(forecast_df['ds'])
                elif fc_method.startswith("Prophet"):
                    try:
                        from prophet import Prophet
                        m = Prophet()
                        m.fit(ts_full[['ds','y']].rename(columns={'ds':'ds','y':'y'}))
                        future = m.make_future_dataframe(periods=fc_months, freq='M')
                        fc = m.predict(future)
                        fc_only = fc[['ds','yhat']].tail(fc_months).rename(columns={'yhat':'y'})
                        forecast_df = fc_only.reset_index(drop=True)
                    except Exception as e:
                        st.warning("Prophet failed or not installed. Falling back to Simple Growth. (" + str(e) + ")")
                        pct = ts_full['y'].pct_change().replace([np.inf, -np.inf], np.nan).dropna()
                        median_pct = pct.median()
                        last = ts_full['y'].iloc[-1]
                        last_date = ts_full.index[-1]
                        rows = []
                        for i in range(1, fc_months+1):
                            last_date = last_date + pd.DateOffset(months=1)
                            last = last * (1 + median_pct)
                            rows.append({"ds": last_date, "y": last})
                        forecast_df = pd.DataFrame(rows)
                        forecast_df['ds'] = pd.to_datetime(forecast_df['ds'])
                # show outputs
                if forecast_df is not None:
                    forecast_df_display = forecast_df.copy()
                    forecast_df_display['ds'] = pd.to_datetime(forecast_df_display['ds'])
                    forecast_df_display = forecast_df_display.rename(columns={'ds':'Date','y':'Forecast'})
                    st.subheader("Forecast Output (preview)")
                    st.dataframe(forecast_df_display.head(12))
                    # Chart: history + forecast
                    hist = ts_full.reset_index()[['ds','y']].rename(columns={'ds':'Date','y': 'Actual'})
                    merged = pd.concat([hist[['Date','Actual']].set_index('Date'), forecast_df_display.set_index('Date')], axis=0)
                    merged = merged.reset_index().rename(columns={'index':'Date'})
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=hist['ds'], y=hist['y'], mode='lines+markers', name='Actual'))
                    fig.add_trace(go.Scatter(x=forecast_df_display['Date'], y=forecast_df_display['Forecast'], mode='lines+markers', name='Forecast'))
                    fig.update_layout(title=f"Forecast ({method_used}) for {fc_target}", xaxis_title='Date', yaxis_title=fc_target)
                    safe_plotly_chart(fig, prefix='forecast_chart')
            except Exception as e:
                st.error('Forecast generation failed: ' + str(e))
    else:
        st.info('Need at least 3 monthly points to produce a forecast.')
else:
    st.info('No suitable date + numeric columns available for forecasting.')

# store forecast_df in locals so other sections can access it
if 'forecast_df' in locals() and isinstance(forecast_df, pd.DataFrame):
    globals()['forecast_df'] = forecast_df



# ---------- Power BI Style Dashboard ----------
if view_mode in ["Dashboard", "Both"]:
    st.markdown("##   Power BI Style Dashboard (interactive)")
    df_dashboard = df.copy()
    date_cols = [c for c in df_dashboard.columns if np.issubdtype(df_dashboard[c].dtype, np.datetime64)]
    if date_cols:
        dcol = date_cols[0]
        min_date = pd.to_datetime(df_dashboard[dcol].min()).date()
        max_date = pd.to_datetime(df_dashboard[dcol].max()).date()
        date_range = st.date_input("Filter by Date range", value=(min_date, max_date))
        if isinstance(date_range, tuple) and len(date_range) == 2:
            start_date, end_date = date_range
            df_dashboard = df_dashboard[(df_dashboard[dcol].dt.date >= start_date) & (df_dashboard[dcol].dt.date <= end_date)]
    slicer_cols = [c for c in df_dashboard.select_dtypes(include=['object','category']).columns.tolist()]
    selected_filters = {}
    with st.expander("Slicers / Filters (multiselect)"):
        for col in slicer_cols:
            opts = list(df_dashboard[col].dropna().unique())
            vals = st.multiselect(f"{col}", opts, default=opts, key=f"slicer_{col}")
            if vals and len(vals) < len(opts):
                selected_filters[col] = vals
    for k, v in selected_filters.items():
        df_dashboard = df_dashboard[df_dashboard[k].isin(v)]
    # Build 7 figures (we'll adapt to requested visuals)
    # Use specific visuals: KPI Gauge, Bar, Line, Pie, Donut, Scatter, Table
    figs = []
    try:
        num_cols_db = df_dashboard.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols_db = df_dashboard.select_dtypes(include=['object','category']).columns.tolist()
        date_cols_db = [c for c in df_dashboard.columns if np.issubdtype(df_dashboard[c].dtype, np.datetime64)]

        # KPI gauge - take first numeric as KPI
        if num_cols_db:
            kpi_val = df_dashboard[num_cols_db[0]].sum()
            max_axis = max(kpi_val, df_dashboard[num_cols_db[0]].max()*1.2)
            fig_g = go.Figure(go.Indicator(mode="gauge+number+delta", value=kpi_val, title={'text':f"Total {num_cols_db[0]}"},
                                           gauge={'axis':{'range':[0, max_axis]}}))
            figs.append(fig_g)
        else:
            figs.append(go.Figure().add_annotation(text="KPI - no numeric column", x=0.5, y=0.5, showarrow=False))

        # Bar chart
        if cat_cols_db and num_cols_db:
            bar_df = df_dashboard.groupby(cat_cols_db[0])[num_cols_db[0]].sum().reset_index().nlargest(20, num_cols_db[0])
            figs.append(px.bar(bar_df, x=cat_cols_db[0], y=num_cols_db[0], title=f"Bar: {num_cols_db[0]} by {cat_cols_db[0]}"))
        else:
            figs.append(go.Figure().add_annotation(text="Bar - insufficient cols", x=0.5, y=0.5, showarrow=False))

        # Line chart (time series)
        if date_cols_db and num_cols_db:
            tsd = df_dashboard.groupby(pd.Grouper(key=date_cols_db[0], freq='M'))[num_cols_db[0]].sum().reset_index()
            figs.append(px.line(tsd, x=date_cols_db[0], y=num_cols_db[0], title=f"Line: {num_cols_db[0]} over time"))
        else:
            figs.append(go.Figure().add_annotation(text="Line - insufficient cols", x=0.5, y=0.5, showarrow=False))

        # Pie + Donut (two similar)
        if cat_cols_db and num_cols_db:
            pie_df = df_dashboard.groupby(cat_cols_db[0])[num_cols_db[0]].sum().reset_index()
            figs.append(px.pie(pie_df, names=cat_cols_db[0], values=num_cols_db[0], title="Pie Chart"))
            figs.append(px.pie(pie_df, names=cat_cols_db[0], values=num_cols_db[0], hole=0.4, title="Donut Chart"))
        else:
            figs.append(go.Figure().add_annotation(text="Pie - insufficient cols", x=0.5, y=0.5, showarrow=False))
            figs.append(go.Figure().add_annotation(text="Donut - insufficient cols", x=0.5, y=0.5, showarrow=False))

        # Scatter
        if len(num_cols_db) >= 2:
            figs.append(px.scatter(df_dashboard, x=num_cols_db[0], y=num_cols_db[1], title=f"Scatter: {num_cols_db[0]} vs {num_cols_db[1]}", hover_data=cat_cols_db))
        else:
            figs.append(go.Figure().add_annotation(text="Scatter - need 2 numeric cols", x=0.5, y=0.5, showarrow=False))

        # Table - top by category
        if cat_cols_db and num_cols_db:
            tbl = df_dashboard.groupby(cat_cols_db[0])[num_cols_db[0]].sum().reset_index().nlargest(50, num_cols_db[0])
            tbl_fig = go.Figure(data=[go.Table(header=dict(values=list(tbl.columns)), cells=dict(values=[tbl[col] for col in tbl.columns]))])
            figs.append(tbl_fig)
        else:
            figs.append(go.Figure().add_annotation(text="Table - insufficient cols", x=0.5, y=0.5, showarrow=False))

    except Exception as e:
        st.error("Error building dashboard figures: " + str(e))

    # Layout display
    st.markdown("### Live charts (Power BI section)")
    c1, c2, c3 = st.columns([1,2,2])
    with c1:
        safe_plotly_chart(figs[0], prefix="pbi_kpi")  # gauge
    with c2:
        safe_plotly_chart(figs[1], prefix="pbi_bar")  # bar
    with c3:
        safe_plotly_chart(figs[2], prefix="pbi_line")  # line
    c4, c5, c6 = st.columns([3,2,2])
    with c4:
        safe_plotly_chart(figs[3], prefix="pbi_pie")
    with c5:
        safe_plotly_chart(figs[4], prefix="pbi_donut")
    with c6:
        safe_plotly_chart(figs[5], prefix="pbi_scatter")
    st.markdown("### Drillable table")
    safe_plotly_chart(figs[6], prefix="pbi_table")

    # Export options for dashboard
    st.markdown("#### Export PowerBI report")
    if st.button("Export Dashboard as multi-page PDF"):
        try:
            tmpf = tempfile.NamedTemporaryFile(delete=False, suffix='.pdf')
            out_path = tmpf.name
            export_figs_as_pdf(figs, out_path, title="PowerBI Report")
            with open(out_path, 'rb') as f:
                st.download_button("Download Dashboard PDF", f.read(), file_name="dashboard_report.pdf", mime="application/pdf")
        except Exception as e:
            st.error("Could not export PDF: " + str(e))
            try:
                tmpzip = tempfile.NamedTemporaryFile(delete=False, suffix='.zip')
                export_charts_zip(figs, tmpzip.name)
                with open(tmpzip.name, 'rb') as f:
                    st.download_button("Download dashboard PNGs (ZIP)", f.read(), file_name='dashboard_pngs.zip', mime='application/zip')
            except Exception as e2:
                st.error("Also failed to create PNG ZIP: " + str(e2))

    if DOCX_AVAILABLE and st.button("Export Dashboard as Word (.docx) IFF available"):
        try:
            doc = Document()
            doc.add_heading('Dashboard Report', level=1)
            for i, fig in enumerate(figs):
                b = fig_to_png_bytes(fig)
                if b:
                    tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
                    tmp.write(b); tmp.flush()
                    doc.add_paragraph(f"Chart {i+1}")
                    doc.add_picture(tmp.name, width=docx.shared.Inches(6))
            tmpdoc = tempfile.NamedTemporaryFile(delete=False, suffix='.docx')
            doc.save(tmpdoc.name)
            with open(tmpdoc.name, 'rb') as f:
                st.download_button("Download DOCX", f.read(), file_name='dashboard_report.docx', mime='application/vnd.openxmlformats-officedocument.wordprocessingml.document')
        except Exception as e:
            st.error("Could not export DOCX: " + str(e))

# ------------------ Enhanced Local Insights (replacement) ------------------
def generate_local_insights(df_local, forecast_df=None):
    insights = []
    try:
        insights.append(f"Dataset contains {df_local.shape[0]} rows and {df_local.shape[1]} columns.")
        missing_total = int(df_local.isna().sum().sum())
        if missing_total > 0:
            insights.append(f"⚠️ Found {missing_total} missing values. Consider cleaning or imputing them.")
        else:
            insights.append("✅ No missing values detected.")
        num_list = df_local.select_dtypes(include=[np.number]).columns.tolist()
        if num_list:
            for c in num_list[:3]:
                s = df_local[c].dropna()
                if len(s) == 0:
                    continue
                insights.append(f"Feature '{c}': min={s.min():.2f}, max={s.max():.2f}, mean={s.mean():.2f}, median={s.median():.2f}.")
                sk = s.skew()
                if abs(sk) > 1.5:
                    insights.append(f" - Note: '{c}' is skewed (skew={sk:.2f}); consider transform or robust methods.")
        # correlation note
        if len(num_list) > 1:
            corr = df_local[num_list].corr().abs()
            high = []
            for i in range(len(corr.columns)):
                for j in range(i+1, len(corr.columns)):
                    v = corr.iloc[i,j]
                    if v > 0.8:
                        high.append((corr.columns[i], corr.columns[j], v))
            if high:
                pairs = ", ".join([f"{a}-{b}({v:.2f})" for a,b,v in high[:5]])
                insights.append(f"High correlations detected: {pairs}. Consider multicollinearity.")
        # forecast commentary
        if forecast_df is not None and not forecast_df.empty:
            try:
                first = float(forecast_df['Forecast'].iloc[0])
                last = float(forecast_df['Forecast'].iloc[-1])
                growth = ((last - first) / first) * 100 if first != 0 else 0
                if growth > 0:
                    insights.append(f"📈 Forecast suggests ~{growth:.2f}% change over the forecast horizon (upward trend)." )
                elif growth < 0:
                    insights.append(f"📉 Forecast suggests ~{abs(growth):.2f}% decline over the forecast horizon.")
                else:
                    insights.append("🔎 Forecast suggests relative stability over the forecast horizon.")
            except Exception:
                pass
        # simple strategic picks
        cat_cols_local = df_local.select_dtypes(include=['object','category']).columns.tolist()
        if cat_cols_local and num_list:
            metric = num_list[0]
            try:
                top = df_local.groupby(cat_cols_local[0])[metric].sum().nlargest(3)
                insights.append("Top performing segments:")
                for idx, val in top.items():
                    insights.append(f" - {idx}: {val:,.0f} {metric}")
            except Exception:
                pass
        insights.append("💡 Recommendation: Focus on top segments, validate data quality, and re-check forecasts with domain knowledge.")
    except Exception as e:
        insights.append("Could not compute insights: " + str(e))
    return "\n".join(insights)

# Try AI via OpenAI only if key present and package installed
openai_key = openai_key_input.strip() if openai_key_input else None
ai_response_text = None
ai_error_msg = None
if openai_key and OPENAI_AVAILABLE:
    try:
        sample = df.sample(min(len(df), 200)) if len(df)>0 else df
        stats = sample.describe(include='all').to_string()
        prompt = "You are a senior data analyst. Provide concise insights and 5 prioritized recommendations based on this dataset summary:\n\n" + stats
        openai.api_key = openai_key
        resp = openai.ChatCompletion.create(model="gpt-3.5-turbo", messages=[{"role":"user","content":prompt}], max_tokens=700, temperature=0.15)
        ai_text = resp.choices[0].message.content
        ai_response_text = ai_text
    except Exception as e:
        ai_error_msg = str(e)
else:
    ai_error_msg = "OpenAI not configured or package missing."

if ai_response_text:
    st.subheader("AI Summary & Recommendations")
    st.write(ai_response_text)
else:
    st.subheader("Local Automated Recommendations (enhanced)")
    local_recs = generate_local_insights(df, None if 'forecast_df' not in locals() else forecast_df)
    st.markdown(local_recs.replace('\n', '  \n'))

# ---------- Final report & flexible downloads (enhanced) ----------
st.markdown("## Final report & Download Center")
download_options = st.multiselect("Choose files to include in download (pick any):", [
    "Cleaned CSV", "Excel Report", "Full PDF Report (charts+insights)", "Dashboard Charts (ZIP)", "DOCX Report (if available)"
])

if st.button("Prepare & Download selected files"):
    # Cleaned CSV
    if "Cleaned CSV" in download_options:
        csv_bytes = df.to_csv(index=False).encode('utf-8')
        st.download_button("Download Cleaned CSV", csv_bytes, "cleaned_data.csv", "text/csv")
    # Excel
    if "Excel Report" in download_options:
        try:
            excel_bytes = io.BytesIO()
            with pd.ExcelWriter(excel_bytes, engine="xlsxwriter") as writer:
                if df_raw is not None:
                    df_raw.to_excel(writer, sheet_name="Raw_Data", index=False)
                df.to_excel(writer, sheet_name="Cleaned_Data", index=False)
                pd.DataFrame(audit).to_excel(writer, sheet_name="Audit_Log", index=False)
                # summary
                summary = {"rows_raw": [len(df_raw) if df_raw is not None else 'N/A'], "rows_cleaned": [len(df)], "generated_at": [datetime.utcnow().isoformat() + 'Z']}
                pd.DataFrame(summary).to_excel(writer, sheet_name="Summary", index=False)
                # forecast
                if 'forecast_df' in locals() and forecast_df is not None:
                    forecast_df.to_excel(writer, sheet_name="Forecast", index=False)
                # insights sheet
                pd.DataFrame({"Insights": generate_local_insights(df, None if 'forecast_df' not in locals() else forecast_df).split('\n')}).to_excel(writer, sheet_name="Insights", index=False)
            st.download_button("Download Excel Report", excel_bytes.getvalue(), "analysis_report.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        except Exception as e:
            st.error("Could not build Excel: " + str(e))
    # Full PDF report (charts + insights)
    if "Full PDF Report (charts+insights)" in download_options:
        try:
            figs_for_pdf = generate_powerbi_figures(df)
            tmpf = tempfile.NamedTemporaryFile(delete=False, suffix='.pdf')
            outp = tmpf.name
            # Build a simple PDF: first page insights text, then chart pages
            if REPORTLAB_AVAILABLE:
                c = rcanvas.Canvas(outp, pagesize=A4)
                c.setFont("Helvetica-Bold", 16); c.drawString(40, 820, "Professional Analysis Report")
                c.setFont("Helvetica", 10)
                y = 800
                lines = generate_local_insights(df, None if 'forecast_df' not in locals() else forecast_df).split('\n')
                for line in lines:
                    c.drawString(40, y, line[:120])
                    y -= 12
                    if y < 60:
                        c.showPage(); y = 800
                c.showPage()
                # Append charts
                export_figs_as_pdf(figs_for_pdf, outp, title="Charts")
            else:
                # PIL fallback
                W, H = (1654, 2339)
                img = Image.new('RGB', (W, H), color='white')
                draw = ImageDraw.Draw(img)
                try:
                    font = ImageFont.truetype("arial.ttf", 14)
                except Exception:
                    font = ImageFont.load_default()
                y = 20
                for line in generate_local_insights(df, None if 'forecast_df' not in locals() else forecast_df).split('\n'):
                    draw.text((20, y), line, fill='black', font=font)
                    y += 18
                    if y > H-60:
                        break
                imgs = [img]
                for f in figs_for_pdf:
                    b = fig_to_png_bytes(f)
                    if b:
                        try:
                            imgs.append(Image.open(io.BytesIO(b)).convert('RGB'))
                        except Exception:
                            pass
                imgs[0].save(outp, save_all=True, append_images=imgs[1:])
            with open(outp, 'rb') as fh:
                st.download_button("Download Full PDF Report", fh.read(), file_name='full_report.pdf', mime='application/pdf')
        except Exception as e:
            st.error("Could not create PDF: " + str(e))
    # Dashboard charts zip
    if "Dashboard Charts (ZIP)" in download_options:
        try:
            figs_zip = generate_powerbi_figures(df)
            tmpzip = tempfile.NamedTemporaryFile(delete=False, suffix='.zip')
            export_charts_zip(figs_zip, tmpzip.name)
            with open(tmpzip.name, 'rb') as fh:
                st.download_button("Download Dashboard Charts ZIP", fh.read(), file_name='dashboard_charts.zip', mime='application/zip')
        except Exception as e:
            st.error("Could not create charts ZIP: " + str(e))
    # DOCX report if available
    if "DOCX Report (if available)" in download_options:
        if DOCX_AVAILABLE:
            try:
                doc = Document()
                doc.add_heading('Professional Analysis Report', level=1)
                for line in generate_local_insights(df, None if 'forecast_df' not in locals() else forecast_df).split('\n'):
                    doc.add_paragraph(line)
                figs_for_doc = generate_powerbi_figures(df)
                for i, fig in enumerate(figs_for_doc):
                    b = fig_to_png_bytes(fig)
                    if b:
                        tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
                        tmp.write(b); tmp.flush()
                        doc.add_paragraph(f"Chart {i+1}")
                        doc.add_picture(tmp.name, width=docx.shared.Inches(6))
                tmpdoc = tempfile.NamedTemporaryFile(delete=False, suffix='.docx')
                doc.save(tmpdoc.name)
                with open(tmpdoc.name, 'rb') as fh:
                    st.download_button("Download DOCX Report", fh.read(), file_name='report.docx', mime='application/vnd.openxmlformats-officedocument.wordprocessingml.document')
            except Exception as e:
                st.error("DOCX export failed: " + str(e))
        else:
            st.info("python-docx not installed; DOCX export unavailable.")

st.caption("Prototype: validate results and refine business rules before production use.")
