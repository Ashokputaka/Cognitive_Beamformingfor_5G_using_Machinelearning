"""
app.py - Cognitive Beamforming for 5G Using Machine Learning

One dashboard that replaces the earlier demo files (beamforming_demo8/10/11,
demomimo, sai, sai1, sai2, sai3).

Tabs
  1. Beam patterns   Uniform, Hamming, Dolph-Chebyshev (SciPy) and MVDR, which senses
                     interferers and places nulls. Every number is measured from
                     the computed pattern. Steering can come from user/base-station
                     locations.
  2. Multi-user      Maximum-ratio vs zero-forcing precoding for several users.
  3. ML beam search  A model trained on simulated channels picks the best narrow
                     beam from a few wide-beam measurements. It is compared with
                     exhaustive search, two-stage search and a naive baseline.
  4. About           Assumptions and limits.

Model: uniform linear array (ULA), line-of-sight channel, azimuth only,
ideal calibration, simulation only.

Run:  streamlit run app.py
"""

import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.signal.windows import chebwin
from sklearn.ensemble import ExtraTreesRegressor

try:  # optional: browser location button
    from streamlit_geolocation import streamlit_geolocation
    HAS_GEO = True
except Exception:
    HAS_GEO = False

st.set_page_config(page_title="Cognitive Beamforming for 5G Using Machine Learning",
                   page_icon="📡", layout="wide")

st.markdown("""
<style>
.block-container {max-width: 1180px; padding-top: 2.2rem; padding-bottom: 3rem;}
h1 {font-size: 2.0rem !important; line-height: 1.2 !important; font-weight: 650 !important;}
h2, h3 {font-weight: 600 !important;}
button[data-baseweb="tab"] {font-size: 1.02rem;}
</style>
""", unsafe_allow_html=True)

# ── Constants ────────────────────────────────────────────────────
THETA = np.linspace(-90, 90, 1801)           # 0.1 degree grid
STEP = float(THETA[1] - THETA[0])
UNIFORM, HAMMING, CHEB, MVDR = "Uniform", "Hamming", "Dolph-Chebyshev", "MVDR (interference-aware)"
COLORS = {UNIFORM: "#6B7280", HAMMING: "#2F6DB5", CHEB: "#3E8E5A", MVDR: "#B8742A"}
C_MARK, C_GRID, C_MUTED = "#B3261E", "#E7E9E4", "#8A8F88"
FONT = dict(family="Source Sans Pro, Segoe UI, Arial, sans-serif", size=13, color="#1E2420")


# ── Array maths ──────────────────────────────────────────────────
def steering(theta_deg, N, d=0.5):
    """Steering vectors a(theta), one row per angle. d is spacing in wavelengths."""
    s = np.sin(np.radians(np.atleast_1d(theta_deg).astype(float)))
    return np.exp(1j * 2 * np.pi * d * np.outer(s, np.arange(N)))


def steering_u(u, N):
    """Steering vectors in the u = sin(theta) domain for half-wavelength spacing."""
    return np.exp(1j * np.pi * np.outer(np.atleast_1d(u), np.arange(N)))


def beam_weights(tech, N, d, theta0, sll_db, interferers, inr_db):
    a0 = steering(theta0, N, d)[0]
    if tech == MVDR:
        R = np.eye(N, dtype=complex)                      # unit noise power
        for ang in interferers:
            ai = steering(ang, N, d)[0]
            R += 10 ** (inr_db / 10) * np.outer(ai, ai.conj())
        Ria = np.linalg.solve(R, a0)
        return Ria / (a0.conj() @ Ria)                    # distortionless toward theta0
    if tech == HAMMING:
        taper = np.hamming(N)
    elif tech == CHEB:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            taper = chebwin(N, at=sll_db)
    else:
        taper = np.ones(N)
    return taper * a0


def pattern_db(w, N, d, theta0):
    A = steering(THETA, N, d)
    g0 = abs(steering(theta0, N, d)[0] @ w.conj())
    p = 20 * np.log10(np.maximum(np.abs(A @ w.conj()) / g0, 1e-12))
    return np.maximum(p, -80.0)


def beam_metrics(w, p_db, N, d, theta0, interferers, inr_db, snr_db):
    a0 = steering(theta0, N, d)[0]
    gain = abs(a0 @ w.conj()) ** 2 / np.real(w.conj() @ w)
    i0 = int(np.abs(THETA - theta0).argmin())
    # -3 dB beamwidth: contiguous region around the steering angle
    l = r = i0
    while l > 0 and p_db[l - 1] >= -3:
        l -= 1
    while r < len(THETA) - 1 and p_db[r + 1] >= -3:
        r += 1
    beamwidth = (r - l + 1) * STEP
    # peak sidelobe: highest level beyond the first nulls on each side of the main lobe
    l = r = i0
    while l > 0 and p_db[l - 1] <= p_db[l]:
        l -= 1
    while r < len(THETA) - 1 and p_db[r + 1] <= p_db[r]:
        r += 1
    outside = np.concatenate([p_db[:l], p_db[r + 1:]])
    psll = float(outside.max()) if outside.size else np.nan
    # level at interferers and output SINR
    R = np.eye(N, dtype=complex)
    lvl = []
    for ang in interferers:
        ai = steering(ang, N, d)[0]
        R += 10 ** (inr_db / 10) * np.outer(ai, ai.conj())
        lvl.append(20 * np.log10(max(abs(ai @ w.conj()) / abs(a0 @ w.conj()), 1e-12)))
    sinr = 10 ** (snr_db / 10) * abs(a0 @ w.conj()) ** 2 / np.real(w.conj() @ R @ w)
    return dict(gain_db=10 * np.log10(gain), beamwidth=beamwidth, psll=psll,
                worst_int=max(lvl) if lvl else np.nan,
                sinr_db=10 * np.log10(sinr), se=np.log2(1 + sinr))


def parse_angles(text, lo=-90.0, hi=90.0):
    vals, bad = [], False
    for part in text.replace(";", ",").split(","):
        if part.strip():
            try:
                v = float(part)
                if lo <= v <= hi:
                    vals.append(v)
                else:
                    bad = True
            except ValueError:
                bad = True
    return vals, bad


# ── Geography ────────────────────────────────────────────────────
def bearing_deg(lat1, lon1, lat2, lon2):
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return float(np.degrees(np.arctan2(y, x)))


def distance_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return float(6371.0 * 2 * np.arcsin(np.sqrt(a)))


def wrap180(x):
    return (x + 180) % 360 - 180


# ── Plot helpers ─────────────────────────────────────────────────
def style(fig, height):
    fig.update_layout(template="plotly_white", height=height, font=FONT,
                      margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="white", plot_bgcolor="white",
                      legend=dict(orientation="h", y=1.12, x=0))
    fig.update_xaxes(showgrid=True, gridcolor=C_GRID, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=C_GRID, zeroline=False)
    return fig


def pattern_figures(curves, theta0, interferers, floor=-60):
    cart = go.Figure()
    polar = go.Figure()
    for name, p in curves.items():
        cart.add_trace(go.Scatter(x=THETA, y=np.maximum(p, floor), mode="lines", name=name,
                                  line=dict(color=COLORS.get(name), width=2)))
        polar.add_trace(go.Scatterpolar(theta=THETA, r=np.maximum(p, floor), mode="lines", name=name,
                                        line=dict(color=COLORS.get(name), width=2), showlegend=False))
    cart.add_vline(x=theta0, line_dash="dash", line_color=C_MARK, line_width=1.5,
                   annotation_text="steering", annotation_position="top")
    for ang in interferers:
        cart.add_vline(x=ang, line_dash="dot", line_color=C_MUTED, line_width=1.5,
                       annotation_text="interferer", annotation_position="bottom")
    cart.update_xaxes(title_text="Angle (degrees)", range=[-90, 90], dtick=30)
    cart.update_yaxes(title_text="Normalised pattern (dB)", range=[floor, 5])
    style(cart, 420)
    polar.update_layout(template="plotly_white", height=420, font=FONT, margin=dict(l=30, r=30, t=40, b=10),
                        polar=dict(radialaxis=dict(range=[floor, 0], tickvals=[-60, -40, -20, 0]),
                                   angularaxis=dict(rotation=90, direction="clockwise",
                                                    tickvals=list(range(-90, 91, 30)))))
    return cart, polar


# ── Sidebar ──────────────────────────────────────────────────────
with st.sidebar:
    st.header("Array settings")
    N = st.slider("Number of antennas (N)", 4, 64, 16)
    snr_db = st.slider("SNR per antenna (dB)", -10, 30, 10,
                       help="Received SNR of a single antenna element before beamforming. "
                            "Beamforming adds up to 10*log10(N) dB on top of this.")
    st.caption("Uniform linear array, line-of-sight channel, azimuth only. All results are simulated.")

# ── Header ───────────────────────────────────────────────────────
st.title("Cognitive Beamforming for 5G Using Machine Learning")
st.write("A base-station antenna array that adapts its beams to the environment: it steers toward the user, "
         "places nulls on interferers, serves several users at once, and uses a machine learning model to find "
         "the best beam from a few measurements.")

tab_beam, tab_mu, tab_ml, tab_about = st.tabs(["Beam patterns", "Multi-user", "ML beam search", "About"])

# ═════════════ TAB 1: BEAM PATTERNS ═════════════
with tab_beam:
    with st.container(border=True):
        c1, c2, c3 = st.columns([1.3, 1, 1], gap="large")
        source = c1.radio("Steering angle from", ["Manual angle", "Base station and user locations"])
        d = c2.slider("Element spacing (d / wavelength)", 0.25, 1.0, 0.5, 0.05,
                      help="Spacing above 0.5 creates grating lobes: extra full-strength beams.")
        techs = c3.multiselect("Techniques to compare", [UNIFORM, HAMMING, CHEB, MVDR],
                               default=[UNIFORM, HAMMING, CHEB, MVDR])

        theta0 = 20.0
        if source == "Manual angle":
            theta0 = float(st.slider("Steering angle (degrees)", -90, 90, 20))
        else:
            g1, g2, g3 = st.columns(3, gap="large")
            bs_lat = g1.number_input("Base station latitude", value=28.7041, format="%.5f")
            bs_lon = g1.number_input("Base station longitude", value=77.1025, format="%.5f")
            boresight = g2.number_input("Array faces (degrees from north)", 0.0, 359.0, 0.0, 1.0,
                                        help="Direction the array points. 0 = north, 90 = east.")
            use_gps = g2.checkbox("Use my browser location", disabled=not HAS_GEO,
                                  help=None if HAS_GEO else "Install streamlit-geolocation to enable this.")
            u_lat, u_lon = 28.7500, 77.1700
            if use_gps and HAS_GEO:
                loc = streamlit_geolocation()
                if loc and loc.get("latitude"):
                    u_lat, u_lon = loc["latitude"], loc["longitude"]
                else:
                    g3.info("Waiting for location permission. Using the example location.")
            u_lat = g3.number_input("User latitude", value=float(u_lat), format="%.5f")
            u_lon = g3.number_input("User longitude", value=float(u_lon), format="%.5f")
            bearing = bearing_deg(bs_lat, bs_lon, u_lat, u_lon)
            rel = wrap180(bearing - boresight)
            theta0 = float(np.clip(rel, -90, 90))
            km = distance_km(bs_lat, bs_lon, u_lat, u_lon)
            mm1, mm2, mm3 = st.columns(3)
            mm1.metric("Distance", f"{km:.2f} km", border=True)
            mm2.metric("Compass bearing", f"{bearing % 360:.1f}°", border=True)
            mm3.metric("Steering angle", f"{theta0:.1f}°", border=True,
                       help="Bearing relative to where the array faces.")
            if abs(rel) > 90:
                st.warning(f"The user is behind the array (relative angle {rel:.0f}°). One array covers "
                           "±90°, so the beam is set to the nearest edge. Rotate the array or add a second sector.")
            st.map(pd.DataFrame({"lat": [bs_lat, u_lat], "lon": [bs_lon, u_lon]}))

        h1, h2, h3 = st.columns([1.2, 1, 1], gap="large")
        int_text = h1.text_input("Interferer angles (degrees, comma separated)", "-40, 50",
                                 help="Directions of unwanted signals. MVDR places nulls there.")
        inr_db = h2.slider("Interferer power above noise (dB)", 0, 40, 20)
        sll_db = h3.slider("Chebyshev sidelobe level (dB below main)", 20, 60, 35)

    interferers, bad = parse_angles(int_text)
    if bad:
        st.warning("Some interferer angles were ignored. Use numbers between -90 and 90, separated by commas.")
    if not techs:
        st.info("Pick at least one technique to compare.")
    else:
        curves, rows = {}, []
        for tech in techs:
            w = beam_weights(tech, N, d, theta0, sll_db, interferers, inr_db)
            p = pattern_db(w, N, d, theta0)
            m = beam_metrics(w, p, N, d, theta0, interferers, inr_db, snr_db)
            curves[tech] = p
            rows.append({"Technique": tech, "Array gain (dB)": m["gain_db"],
                         "-3 dB beamwidth (°)": m["beamwidth"], "Peak sidelobe (dB)": m["psll"],
                         "Worst level at interferers (dB)": m["worst_int"],
                         "Output SINR (dB)": m["sinr_db"], "Spectral efficiency (bit/s/Hz)": m["se"]})
        table = pd.DataFrame(rows)

        cart, polar = pattern_figures(curves, theta0, interferers)
        pc1, pc2 = st.columns([1.5, 1], gap="large")
        with pc1:
            with st.container(border=True):
                st.subheader("Gain versus angle")
                st.plotly_chart(cart, theme=None, width="stretch", key="cart")
        with pc2:
            with st.container(border=True):
                st.subheader("Polar view")
                st.plotly_chart(polar, theme=None, width="stretch", key="polar")

        with st.container(border=True):
            st.subheader("Measured performance")
            st.dataframe(table, hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.2f") for c in table.columns[1:]})
            st.caption(
                f"Computed from the patterns above for N = {N}, steering {theta0:.1f}°, SNR per antenna "
                f"{snr_db} dB. Array gain is relative to one antenna. Output SINR includes "
                f"{len(interferers)} interferer(s) {inr_db} dB above noise. Spectral efficiency is "
                "log2(1 + SINR) with perfect channel knowledge."
            )
            if d > 0.5 and (table["Peak sidelobe (dB)"] > -3).any():
                st.caption("Peak sidelobe near 0 dB at this spacing is a grating lobe, not a measurement error.")
            export = pd.DataFrame({"angle_deg": THETA, **{k: v for k, v in curves.items()}})
            st.download_button("Download patterns (CSV)", export.to_csv(index=False).encode("utf-8"),
                               file_name="beam_patterns.csv", mime="text/csv")

# ═════════════ TAB 2: MULTI-USER ═════════════
with tab_mu:
    with st.container(border=True):
        m1, m2 = st.columns([1.5, 1], gap="large")
        user_text = m1.text_input("User angles (degrees, comma separated)", "-35, 5, 40",
                                  help="Up to 8 users, each at a different angle.")
        precoder = m2.radio("Show beams for", ["Zero-forcing", "Maximum-ratio"], horizontal=True)
    angles, bad_u = parse_angles(user_text)
    if bad_u:
        st.warning("Some user angles were ignored. Use numbers between -90 and 90.")
    angles = angles[:8]
    K = len(angles)
    if K == 0:
        st.info("Enter at least one user angle.")
    elif K > N:
        st.warning(f"{K} users need at least {K} antennas. Increase N in the sidebar.")
    else:
        H = steering(angles, N, 0.5).T                         # N x K channels
        W_mrt = H / np.sqrt(N * K)                             # total power 1, equal split
        W_zf, zf_ok = None, np.linalg.matrix_rank(H) == K
        if zf_ok:
            Wz = H @ np.linalg.inv(H.conj().T @ H)
            W_zf = Wz / np.linalg.norm(Wz, axis=0) / np.sqrt(K)
        snr = 10 ** (snr_db / 10)

        def sinr_of(W):
            G = np.abs(H.conj().T @ W) ** 2
            sig = np.diag(G)
            interf = G.sum(axis=1) - sig
            return snr * sig / (snr * interf + 1)

        s_mrt = sinr_of(W_mrt)
        s_zf = sinr_of(W_zf) if zf_ok else None
        res = pd.DataFrame({"User": [f"User {i + 1}" for i in range(K)], "Angle (°)": angles,
                            "SINR, maximum-ratio (dB)": 10 * np.log10(s_mrt),
                            "Rate, maximum-ratio (bit/s/Hz)": np.log2(1 + s_mrt)})
        if zf_ok:
            res["SINR, zero-forcing (dB)"] = 10 * np.log10(s_zf)
            res["Rate, zero-forcing (bit/s/Hz)"] = np.log2(1 + s_zf)
        else:
            st.warning("Two users are too close together for zero-forcing (their channels are almost identical).")

        k1, k2, k3 = st.columns(3)
        k1.metric("Users served", f"{K}", border=True)
        k2.metric("Sum rate, maximum-ratio", f"{np.log2(1 + s_mrt).sum():.2f} bit/s/Hz", border=True)
        if zf_ok:
            k3.metric("Sum rate, zero-forcing", f"{np.log2(1 + s_zf).sum():.2f} bit/s/Hz", border=True,
                      delta=f"{np.log2(1 + s_zf).sum() - np.log2(1 + s_mrt).sum():+.2f} vs maximum-ratio",
                      delta_color="off")

        u_sorted = np.sort(np.sin(np.radians(angles)))
        if K > 1 and np.diff(u_sorted).min() < 2 / N:
            st.caption(f"Some users are closer than the array can separate (about {np.degrees(np.arcsin(2 / N)):.0f}° "
                       "near broadside). Their beams overlap, so zero-forcing must give up signal power.")
        W_show = W_zf if (precoder == "Zero-forcing" and zf_ok) else W_mrt
        A = steering(THETA, N, 0.5)
        fig = go.Figure()
        palette = ["#2F6DB5", "#3E8E5A", "#B8742A", "#7A4EA3", "#2A8C8C", "#B3261E", "#6B7280", "#8C6D1F"]
        for j in range(K):
            g = 10 * np.log10(np.abs(A.conj() @ W_show[:, j]) ** 2 + 1e-12)
            fig.add_trace(go.Scatter(x=THETA, y=np.maximum(g, -40), mode="lines",
                                     name=f"Beam for user {j + 1}", line=dict(color=palette[j % 8], width=2)))
            fig.add_vline(x=angles[j], line_dash="dot", line_color=palette[j % 8], line_width=1)
        fig.update_xaxes(title_text="Angle (degrees)", range=[-90, 90], dtick=30)
        fig.update_yaxes(title_text="Gain relative to one antenna (dB)", range=[-40, 15])
        style(fig, 400)
        with st.container(border=True):
            st.subheader(f"Beams with {precoder.lower()} precoding")
            st.plotly_chart(fig, theme=None, width="stretch", key="mu")
            st.caption("Dotted lines mark the users. With zero-forcing, each beam has a null at every other user. "
                       "Total transmit power is shared equally between users.")
        with st.container(border=True):
            st.subheader("Per-user results")
            st.dataframe(res, hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.2f") for c in res.columns[1:]})
            st.caption("Maximum-ratio maximises each user's own signal but leaks power to the others. "
                       "Zero-forcing removes that leakage at the cost of some signal power, so it wins when users are "
                       "well separated and SNR is high, and loses when users are close together.")

# ═════════════ TAB 3: ML BEAM SEARCH ═════════════
@st.cache_data(show_spinner="Simulating channels and training the model...")
def ml_experiment(N, M, Ns, snr_db, n_train, fov_deg, seed=0):
    rng = np.random.default_rng(seed)
    K = 2 * N
    u_k = -1 + (2 * np.arange(K) + 1) / K                       # narrow-beam centres
    Wn = steering_u(u_k, N) / np.sqrt(N)
    u_p = -1 + (2 * np.arange(M) + 1) / M                       # wide-beam centres
    Wp = np.zeros((M, N), complex)
    Wp[:, :Ns] = steering_u(u_p, Ns) / np.sqrt(Ns)              # wide beams from a sub-array
    snr = 10 ** (snr_db / 10)
    umax = np.sin(np.radians(fov_deg))

    def draw(n):
        u = rng.uniform(-umax, umax, n)
        h = steering_u(u, N)
        noise = (rng.normal(size=(n, N)) + 1j * rng.normal(size=(n, N))) / np.sqrt(2)
        x = np.sqrt(snr) * h + noise
        return u, np.abs(h @ Wn.conj().T) ** 2, np.abs(x @ Wn.conj().T) ** 2, np.abs(x @ Wp.conj().T) ** 2

    def feats(p):
        return 10 * np.log10(p / p.sum(axis=1, keepdims=True) + 1e-6)

    u_tr, _, _, pw_tr = draw(n_train)
    u_te, gain_te, pn_te, pw_te = draw(2000)
    model = ExtraTreesRegressor(n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=seed)
    model.fit(feats(pw_tr), u_tr)
    u_hat = np.clip(model.predict(feats(pw_te)), -1, 1)

    best = gain_te.argmax(1)
    oracle = gain_te.max(1)
    idx = np.arange(len(u_te))
    sel_ml = np.abs(u_hat[:, None] - u_k[None]).argmin(1)
    sel_wide = np.abs(u_p[pw_te.argmax(1)][:, None] - u_k[None]).argmin(1)
    radius = 2
    sel_two = np.empty(len(u_te), int)
    for i in range(len(u_te)):
        lo, hi = max(0, sel_wide[i] - radius), min(K, sel_wide[i] + radius + 1)
        sel_two[i] = lo + pn_te[i, lo:hi].argmax()
    methods = {"Exhaustive search": (pn_te.argmax(1), K),
               "Two-stage search": (sel_two, M + 2 * radius + 1),
               "ML from wide beams": (sel_ml, M),
               "Strongest wide beam only": (sel_wide, M),
               "Fixed broadside beam": (np.full(len(u_te), int(np.abs(u_k).argmin())), 0)}
    rows = []
    for name, (sel, meas) in methods.items():
        loss = 10 * np.log10(oracle / gain_te[idx, sel])
        rows.append({"Method": name, "Measurements": meas,
                     "Exact best beam (%)": 100 * np.mean(sel == best),
                     "Within 1 beam (%)": 100 * np.mean(np.abs(sel - best) <= 1),
                     "Mean SNR loss (dB)": float(loss.mean()),
                     "95th percentile loss (dB)": float(np.percentile(loss, 95))})
    show = rng.choice(len(u_te), 400, replace=False)
    scatter = (np.degrees(np.arcsin(u_te[show])), np.degrees(np.arcsin(u_hat[show])))
    return pd.DataFrame(rows), scatter, K


with tab_ml:
    st.write("The base station must find the best narrow beam for a user at an unknown angle. Trying every beam "
             "is accurate but slow. Here a model learns to pick the beam from just a few measurements through wide "
             "beams, and its accuracy is measured against the alternatives on simulated test users.")
    with st.container(border=True):
        e1, e2, e3, e4 = st.columns(4, gap="large")
        M = e1.slider("Wide-beam measurements (M)", 4, 16, 8)
        Ns = e2.slider("Antennas in wide-beam sub-array", 2, N, min(6, N),
                       help="Fewer antennas give wider beams that cover more angles but have less gain.")
        n_train = e3.slider("Training users", 1000, 10000, 4000, 500)
        fov = e4.slider("User field of view (±degrees)", 30, 80, 60)

    results, (u_true, u_pred), Kb = ml_experiment(N, M, Ns, snr_db, n_train, fov)
    ml = results.set_index("Method").loc["ML from wide beams"]
    ex = results.set_index("Method").loc["Exhaustive search"]
    nai = results.set_index("Method").loc["Strongest wide beam only"]
    two = results.set_index("Method").loc["Two-stage search"]

    r1, r2, r3 = st.columns(3)
    r1.metric("Measurements used by ML", f"{M} of {Kb}", border=True,
              help=f"Exhaustive search measures all {Kb} narrow beams.")
    r2.metric("Mean SNR loss with ML", f"{ml['Mean SNR loss (dB)']:.2f} dB", border=True,
              help="Loss compared with always choosing the truly best beam.")
    r3.metric("ML within 1 beam of best", f"{ml['Within 1 beam (%)']:.1f} %", border=True)

    with st.container(border=True):
        st.subheader("Comparison on 2,000 simulated test users")
        st.dataframe(results, hide_index=True, width="stretch",
                     column_config={"Measurements": st.column_config.NumberColumn(format="%d"),
                                    **{c: st.column_config.NumberColumn(format="%.2f") for c in results.columns[2:]}})
        verdict = (f"With {M} measurements instead of {Kb}, the model loses {ml['Mean SNR loss (dB)']:.2f} dB on average "
                   f"against the best beam. Exhaustive search loses {ex['Mean SNR loss (dB)']:.2f} dB but needs {Kb} "
                   f"measurements, and two-stage search loses {two['Mean SNR loss (dB)']:.2f} dB with "
                   f"{int(two['Measurements'])}. Using only the strongest wide beam, with no model, loses "
                   f"{nai['Mean SNR loss (dB)']:.2f} dB.")
        if ml["Mean SNR loss (dB)"] > 0.8 * nai["Mean SNR loss (dB)"]:
            verdict += " At this SNR the model is not clearly better than the no-model baseline."
        elif ml["Mean SNR loss (dB)"] > two["Mean SNR loss (dB)"]:
            verdict += (" Two-stage search is more accurate here; the model's advantage is needing fewer "
                        "measurements.")
        st.write(verdict)
        st.caption("SNR loss is the gain of the chosen beam compared with the best beam, in dB, measured on noise-free "
                   "channels. Measurements for the search methods are noisy at the SNR set in the sidebar. "
                   "Try lowering the SNR to see where the model stops working.")

    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Predicted versus true angle")
            f1 = go.Figure()
            f1.add_trace(go.Scatter(x=u_true, y=u_pred, mode="markers", name="Test users",
                                    marker=dict(color="#2F6DB5", size=5, opacity=0.6)))
            f1.add_trace(go.Scatter(x=[-fov, fov], y=[-fov, fov], mode="lines", name="Perfect",
                                    line=dict(color=C_MARK, dash="dash")))
            f1.update_xaxes(title_text="True angle (degrees)")
            f1.update_yaxes(title_text="Predicted angle (degrees)")
            style(f1, 360)
            st.plotly_chart(f1, theme=None, width="stretch", key="ml_scatter")
    with right:
        with st.container(border=True):
            st.subheader("Mean SNR loss by method")
            f2 = go.Figure(go.Bar(x=results["Method"], y=results["Mean SNR loss (dB)"],
                                  marker_color=["#6B7280", "#B8742A", "#3E8E5A", "#2F6DB5", "#B3261E"],
                                  text=[f"{v:.2f}" for v in results["Mean SNR loss (dB)"]], textposition="outside"))
            f2.update_yaxes(title_text="Mean SNR loss (dB, lower is better)")
            style(f2, 360)
            st.plotly_chart(f2, theme=None, width="stretch", key="ml_bar")

    with st.expander("How the experiment works"):
        st.markdown(f"""
- The array has N = {N} antennas and a codebook of {Kb} narrow beams spread over all angles.
- Each test user sits at a random angle within ±{fov}°. The channel is line-of-sight with complex noise.
- **Exhaustive search** measures all {Kb} narrow beams and picks the strongest.
- **Two-stage search** measures {M} wide beams, then the 5 narrow beams around the strongest one.
- **ML** measures only the {M} wide beams. The wide beams come from the first {Ns} antennas. An extra-trees regressor, trained on {n_train:,} simulated users, turns the relative wide-beam powers into an angle, and the nearest narrow beam is chosen.
- **Strongest wide beam only** is the same {M} measurements with no model, so the gap to ML shows what the model adds.
- Scores are measured on 2,000 separate test users with a fixed random seed.
""")

# ═════════════ TAB 4: ABOUT ═════════════
with tab_about:
    with st.container(border=True):
        st.subheader("What each tab computes")
        st.markdown("""
- **Beam patterns:** the array response of a uniform linear array for four weightings. Beamwidth, peak sidelobe, gain, level at interferers and output SINR are all read from the computed pattern or covariance, not assigned.
- **MVDR** uses the interferer angles and power to build weights with nulls in those directions, which is the adaptive, environment-aware part.
- **Multi-user:** maximum-ratio and zero-forcing precoding with equal power split, with SINR and rate for every user.
- **ML beam search:** a regression model trained on simulated channels, compared with exhaustive and two-stage search.
""")
    with st.container(border=True):
        st.subheader("Limits to keep in mind")
        st.markdown("""
- Uniform linear array, line-of-sight channel, azimuth only. No fading, reflections, mutual coupling or hardware errors.
- The ML model is trained and tested on the same simulated channel type, so its scores do not predict real-network performance.
- Perfect channel knowledge is assumed for spectral efficiency and for the multi-user precoders.
- Steering from locations uses a flat compass bearing and ignores terrain and obstacles.
- All results are simulation only.
""")
