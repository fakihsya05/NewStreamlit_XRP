import math
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler

MODEL_DIR = "models"
SCENARIO_CONFIG = {
    "90:10": {"ratio": 0.9, "model": "model_90_10.keras", "scaler": "scaler_90_10.pkl"},
    "80:20": {"ratio": 0.8, "model": "model_80_20.keras", "scaler": "scaler_80_20.pkl"},
    "70:30": {"ratio": 0.7, "model": "model_70_30.keras", "scaler": "scaler_70_30.pkl"},
}

st.set_page_config(page_title="Prediksi Harga XRP LSTM", layout="wide")
st.title("Prediksi Harga Cryptocurrency XRP (LSTM)")
st.caption("UNDUH DATASET DI GITHUB")
st.caption("Pilih skenario split data sesuai model hasil training notebook: 90:10, 80:20, atau 70:30.")

@st.cache_resource
def load_artifacts(model_path: str, scaler_path: str):
    model = tf.keras.models.load_model(model_path, compile=False)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    if not isinstance(scaler, MinMaxScaler):
        raise TypeError("Scaler yang dimuat bukan MinMaxScaler.")

    return model, scaler


with st.sidebar:
    st.header("Pengaturan")
    scenario = st.selectbox("Pilih skenario split", options=list(SCENARIO_CONFIG.keys()), index=0)
    n_future = st.number_input("Langkah prediksi ke depan", min_value=1, max_value=365, value=30, step=1)
    freq = st.selectbox("Frekuensi tanggal future", options=["D", "B", "H"], index=0)
    tail_n = st.number_input(
        "Tampilkan historis terakhir (baris)", min_value=60, max_value=5000, value=300, step=10
    )

scenario_cfg = SCENARIO_CONFIG[scenario]
model_path = os.path.join(MODEL_DIR, scenario_cfg["model"])
scaler_path = os.path.join(MODEL_DIR, scenario_cfg["scaler"])

try:
    model, scaler = load_artifacts(model_path, scaler_path)
except Exception as e:
    st.error(f"Gagal memuat artefak skenario {scenario}. Detail: {e}")
    st.stop()

input_shape = model.input_shape
if not isinstance(input_shape, tuple) or len(input_shape) < 3 or input_shape[1] is None:
    st.error("Input shape model tidak valid. Pastikan model LSTM memiliki format (None, lookback, 1).")
    st.stop()

lookback = int(input_shape[1])

uploaded = st.file_uploader("Upload CSV dengan kolom Date dan Close", type=["csv"])
if not uploaded:
    st.info("Silakan upload dataset untuk mulai evaluasi dan prediksi.")
    st.stop()

df = pd.read_csv(uploaded)
if "Date" not in df.columns or "Close" not in df.columns:
    st.error("CSV harus memiliki kolom Date dan Close.")
    st.stop()

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
df = df[["Date", "Close"]].dropna().sort_values("Date").reset_index(drop=True)

if len(df) <= lookback:
    st.error(f"Jumlah data ({len(df)}) harus lebih besar dari lookback model ({lookback}).")
    st.stop()

split_idx = int(len(df) * scenario_cfg["ratio"])
if split_idx <= lookback or split_idx >= len(df):
    st.error("Split data tidak valid untuk ukuran dataset ini.")
    st.stop()

scaled_all = scaler.transform(df[["Close"]])

X, y = [], []
for i in range(lookback, len(scaled_all)):
    X.append(scaled_all[i - lookback : i, 0])
    y.append(scaled_all[i, 0])

X = np.array(X, dtype="float32")[..., np.newaxis]
y = np.array(y, dtype="float32")

idx_all = np.arange(len(scaled_all))
idx_target = idx_all[lookback:]
test_mask = idx_target >= split_idx

X_test = X[test_mask]
y_test = y[test_mask]
dates_test = df["Date"].iloc[idx_target[test_mask]].reset_index(drop=True)

if len(X_test) == 0:
    st.error("Data test kosong untuk skenario ini. Coba dataset yang lebih panjang.")
    st.stop()

y_pred_scaled = model.predict(X_test, verbose=0)
y_pred_raw = scaler.inverse_transform(y_pred_scaled).ravel()
y_test_raw = scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()

rmse = math.sqrt(mean_squared_error(y_test_raw, y_pred_raw))
mae = mean_absolute_error(y_test_raw, y_pred_raw)
mape = mean_absolute_percentage_error(y_test_raw, y_pred_raw) * 100
r2 = r2_score(y_test_raw, y_pred_raw)

compare_df = pd.DataFrame(
    {
        "Date": dates_test,
        "Actual_Close": y_test_raw,
        "Predicted_Close": y_pred_raw,
    }
)

last_window = scaled_all[-lookback:].reshape(1, lookback, 1).astype("float32")
future_scaled = []
window = last_window.copy()
for _ in range(n_future):
    next_scaled = model.predict(window, verbose=0)[0, 0]
    future_scaled.append(next_scaled)
    window = np.append(window[:, 1:, :], [[[next_scaled]]], axis=1)

future_pred = scaler.inverse_transform(np.array(future_scaled).reshape(-1, 1)).ravel()
future_dates = pd.date_range(start=df["Date"].iloc[-1], periods=n_future + 1, freq=freq)[1:]
future_df = pd.DataFrame({"Date": future_dates, "Predicted_Close": future_pred})

st.subheader("Ringkasan")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Skenario model", scenario)
c2.metric("Jumlah data", len(df))
c3.metric("Lookback model", lookback)
c4.metric("Jumlah data test", len(compare_df))

st.subheader("Metrik Evaluasi (Test Set)")
m1, m2, m3, m4 = st.columns(4)
m1.metric("RMSE", f"{rmse:.4f}")
m2.metric("MAE", f"{mae:.4f}")
m3.metric("MAPE", f"{mape:.2f}%")
m4.metric("R-squared", f"{r2:.4f}")

st.subheader(f"Visualisasi Harga Aktual vs Prediksi (Split {scenario})")
fig1, ax1 = plt.subplots(figsize=(12, 5))
ax1.plot(compare_df["Date"], compare_df["Actual_Close"], label="Actual Close", color="black", linewidth=2)
ax1.plot(compare_df["Date"], compare_df["Predicted_Close"], label="Predicted Close", color="orange", linewidth=1.6)
ax1.set_xlabel("Tanggal")
ax1.set_ylabel("Harga")
ax1.set_title(f"Actual vs Predicted Close - Test Set ({scenario})")
ax1.grid(True, alpha=0.3)
ax1.legend()
st.pyplot(fig1, use_container_width=True)

st.subheader("Visualisasi Historis dan Forecast")
fig2, ax2 = plt.subplots(figsize=(12, 5))
tail_df = df.tail(tail_n)
ax2.plot(tail_df["Date"], tail_df["Close"], label="Historical Close", color="steelblue")
ax2.plot(future_df["Date"], future_df["Predicted_Close"], label="Forecasted Close", linestyle="--", color="tomato")
ax2.set_xlabel("Tanggal")
ax2.set_ylabel("Harga")
ax2.set_title("Historis vs Forecast")
ax2.grid(True, alpha=0.3)
ax2.legend()
st.pyplot(fig2, use_container_width=True)

st.subheader("Tabel Perbandingan Harga Aktual vs Prediksi")
st.dataframe(compare_df, use_container_width=True)

st.subheader("Tabel Prediksi Future")
st.dataframe(future_df, use_container_width=True)

compare_csv = compare_df.to_csv(index=False).encode("utf-8")
st.download_button(
    "Unduh CSV Aktual vs Prediksi",
    data=compare_csv,
    file_name=f"aktual_vs_prediksi_{scenario.replace(':', '_')}.csv",
    mime="text/csv",
)

future_csv = future_df.to_csv(index=False).encode("utf-8")
st.download_button(
    "Unduh CSV Prediksi Future",
    data=future_csv,
    file_name=f"prediksi_future_{scenario.replace(':', '_')}.csv",
    mime="text/csv",
)

st.success("Evaluasi dan prediksi selesai.")