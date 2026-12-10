import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

st.set_page_config(page_title="Simulator Subscriber Netflix", layout="wide")


@st.cache_data
def muat_data():
    df = pd.read_csv("netflix_subscription.csv")
    df["Tanggal"] = pd.to_datetime(df["Time Period"], dayfirst=True)
    df["U"] = df["Subscribers"] / 1e6
    df["t"] = (df["Tanggal"] - df["Tanggal"].iloc[0]).dt.days / 365.25
    return df


def f_terbatas(U, r, Umax):
    return r * (Umax - U)


def f_logistik(U, r, K):
    return r * U * (1 - U / K)


MODEL = {"Eksponensial terbatas: dU/dt = r (Umax - U)": f_terbatas, "Logistik: dU/dt = r U (1 - U/K)": f_logistik}


def euler(f, U0, t_eval, params, h):
    hasil = [U0]
    for i in range(1, len(t_eval)):
        dt = t_eval[i] - t_eval[i - 1]
        n = max(1, int(np.ceil(dt / h - 1e-9)))
        hh = dt / n
        u = hasil[-1]
        for _ in range(n):
            u = u + hh * f(u, *params)
        hasil.append(u)
    return np.array(hasil)


def metrik(y, yhat):
    rmse = float(np.sqrt(np.mean((y - yhat) ** 2)))
    mape = float(np.mean(np.abs((y - yhat) / y)) * 100)
    r2 = float(1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2))
    return rmse, mape, r2


df = muat_data()
t, U = df["t"].to_numpy(), df["U"].to_numpy()
U0 = float(U[0])

st.title("Simulator Pertumbuhan Subscriber Netflix")
st.caption("Metode Euler untuk model sistem dinamik, dibandingkan dengan data kuartalan Netflix 2013-2023 (juta subscriber).")

# ---------------- Panel kiri: pengaturan ----------------
nama_model = st.sidebar.selectbox("Model", list(MODEL))
f = MODEL[nama_model]
logistik = f is f_logistik
r_awal, k_awal = (0.3412, 302.5) if logistik else (0.1047, 296.6)
label_k = "Kapasitas K (juta)" if logistik else "Kapasitas pasar Umax (juta)"

if "r" not in st.session_state or st.session_state.get("model_aktif") != nama_model:
    st.session_state.update(r=r_awal, k=k_awal, model_aktif=nama_model)

if st.sidebar.button("Kalibrasi otomatis dari data"):
    if logistik:
        hasil = least_squares(lambda p: euler(f, U0, t, tuple(p), 0.25) - U, [0.3, 300.0], bounds=([1e-4, float(U.max())], [3.0, 2000.0]))
        st.session_state.update(r=float(hasil.x[0]), k=float(hasil.x[1]))
    else:
        umax = st.session_state.k
        hasil = least_squares(lambda p: euler(f, U0, t, (p[0], umax), 0.25) - U, [0.1], bounds=([1e-4], [2.0]))
        st.session_state.update(r=float(hasil.x[0]))

r = st.sidebar.slider("Laju pertumbuhan r (per tahun)", 0.001, 1.0, float(round(st.session_state.r, 4)), 0.001, format="%.3f")
K = st.sidebar.slider(label_k, float(U.max()), 1000.0, float(round(st.session_state.k, 1)), 1.0)
h = st.sidebar.select_slider("Langkah Euler h (tahun)", options=[0.025, 0.05, 0.1, 0.25], value=0.25)
horizon = st.sidebar.slider("Proyeksi setelah Okt 2023 (tahun)", 0, 8, 5)

st.sidebar.markdown("---")
whatif = st.sidebar.checkbox("Bandingkan dengan skenario What-If", value=True)
if whatif:
    faktor_r = st.sidebar.slider("Skenario: r diubah menjadi (x)", 0.2, 2.0, 0.5, 0.1)
    faktor_k = st.sidebar.slider("Skenario: kapasitas diubah menjadi (x)", 0.5, 2.0, 1.0, 0.1)

# ---------------- Simulasi ----------------
t_akhir = float(t[-1]) + horizon
t_f = np.arange(0, np.ceil(t_akhir * 4) / 4 + 1e-9, 0.25)
tgl_f = df["Tanggal"].iloc[0] + pd.to_timedelta(t_f * 365.25, unit="D")
label_akhir = (tgl_f[-1] + pd.Timedelta(days=5)).strftime("%b %Y")
sim = euler(f, U0, t_f, (r, K), h)
sim_data = euler(f, U0, t, (r, K), h)
rmse, mape, r2 = metrik(U, sim_data)

k1, k2, k3, k4 = st.columns(4)
k1.metric("RMSE terhadap data", f"{rmse:.2f} juta")
k2.metric("MAPE", f"{mape:.1f}%")
k3.metric("R²", f"{r2:.3f}")
k4.metric(f"Proyeksi {label_akhir}", f"{sim[-1]:.1f} juta")

fig, ax = plt.subplots(figsize=(10, 5))
ax.scatter(df["Tanggal"], U, color="black", s=14, label="Data asli", zorder=3)
ax.plot(tgl_f, sim, color="red", lw=2, label=f"Simulasi (r = {r:.3f}, kapasitas = {K:.0f} juta)")
if whatif:
    sim2 = euler(f, U0, t_f, (r * faktor_r, K * faktor_k), h)
    ax.plot(tgl_f, sim2, color="blue", lw=1.6, ls="--", label=f"What-If (r x {faktor_r}, kapasitas x {faktor_k})")
    st.info(f"Pada {label_akhir}: baseline {sim[-1]:.1f} juta, skenario What-If {sim2[-1]:.1f} juta ({sim2[-1] - sim[-1]:+.1f} juta).")
ax.axvline(df["Tanggal"].iloc[-1], color="gray", ls=":")
ax.set_xlabel("Tahun"); ax.set_ylabel("Subscriber (juta)"); ax.grid(alpha=0.4); ax.legend(fontsize=9)
ax.set_title("Data Netflix vs Simulasi Euler")
st.pyplot(fig)

st.markdown(
    "**Catatan.** Model eksponensial terbatas tidak memuat fase percepatan sehingga kecocokannya terhadap data ini terbatas; "
    "model logistik lebih cocok. Proyeksi adalah ekstrapolasi dan semakin tidak pasti bila jauh dari data."
)
with st.expander("Lihat data"):
    st.dataframe(df[["Time Period", "Subscribers"]], width="stretch")
