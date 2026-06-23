"""
Wind Turbine Analytics Suite
Advanced analytics for wind turbine performance monitoring, anomaly detection,
power curve analysis, and predictive maintenance.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional
from scipy import stats
from scipy.optimize import curve_fit
from scipy.signal import welch
from sklearn.ensemble import IsolationForest, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# 1. TURBINE CONFIGURATION
# ─────────────────────────────────────────────

@dataclass
class TurbineSpec:
    """Physical and electrical specifications of a wind turbine."""
    turbine_id: str
    rated_power_kw: float          # Rated (nameplate) power in kW
    rotor_diameter_m: float        # Rotor diameter in metres
    hub_height_m: float            # Hub height in metres
    cut_in_speed_ms: float = 3.0   # Wind speed at which turbine starts generating
    rated_speed_ms: float = 12.0   # Wind speed at rated power
    cut_out_speed_ms: float = 25.0 # Wind speed at which turbine shuts down
    air_density_ref: float = 1.225 # Reference air density (kg/m³ at sea level, 15°C)
    cp_max: float = 0.45           # Maximum power coefficient (Betz limit ≈ 0.593)

    @property
    def swept_area_m2(self) -> float:
        return np.pi * (self.rotor_diameter_m / 2) ** 2

    def theoretical_power_kw(self, wind_speed: float, air_density: float = None) -> float:
        """Betz law: P = 0.5 * ρ * A * Cp * v³"""
        rho = air_density or self.air_density_ref
        p = 0.5 * rho * self.swept_area_m2 * self.cp_max * wind_speed**3 / 1000
        return min(p, self.rated_power_kw)


# ─────────────────────────────────────────────
# 2. SCADA DATA SIMULATOR
# ─────────────────────────────────────────────

class SCADASimulator:
    """
    Generates realistic 10-minute SCADA data for one or more turbines,
    including synthetic faults and degradation patterns.
    """

    def __init__(self, spec: TurbineSpec, seed: int = 42):
        self.spec = spec
        self.rng = np.random.default_rng(seed)

    def _weibull_wind(self, n: int, shape: float = 2.0, scale: float = 8.0) -> np.ndarray:
        """Weibull-distributed wind speeds (typical for wind resource modelling)."""
        return self.rng.weibull(shape, n) * scale

    def _power_curve(self, wind_speed: np.ndarray) -> np.ndarray:
        """Smooth IEC-like power curve with noise."""
        s = self.spec
        power = np.zeros_like(wind_speed)
        mask_ramp = (wind_speed >= s.cut_in_speed_ms) & (wind_speed < s.rated_speed_ms)
        mask_rated = (wind_speed >= s.rated_speed_ms) & (wind_speed <= s.cut_out_speed_ms)

        # Cubic ramp-up in the operational region
        power[mask_ramp] = s.rated_power_kw * (
            (wind_speed[mask_ramp] - s.cut_in_speed_ms) /
            (s.rated_speed_ms - s.cut_in_speed_ms)
        ) ** 3

        power[mask_rated] = s.rated_power_kw
        noise = self.rng.normal(0, s.rated_power_kw * 0.015, len(power))
        return np.clip(power + noise, 0, s.rated_power_kw)

    def generate(
        self,
        n_samples: int = 52560,        # ~1 year of 10-min data
        fault_fraction: float = 0.02,  # Fraction of samples with injected faults
    ) -> pd.DataFrame:
        """Return a DataFrame of synthetic SCADA observations."""
        timestamps = pd.date_range("2024-01-01", periods=n_samples, freq="10min")
        wind_speed = self._weibull_wind(n_samples)
        # Diurnal pattern: slightly higher wind at night
        hour = timestamps.hour.values
        diurnal = 1.0 + 0.08 * np.cos(2 * np.pi * (hour - 14) / 24)
        wind_speed = wind_speed * diurnal

        ambient_temp = 15 + 10 * np.sin(2 * np.pi * timestamps.dayofyear.values / 365) \
                       + self.rng.normal(0, 3, n_samples)

        rotor_rpm = np.clip(
            (wind_speed / self.spec.rated_speed_ms) * 15 + self.rng.normal(0, 0.3, n_samples),
            0, 18
        )
        power = self._power_curve(wind_speed)
        generator_temp = 60 + power / self.spec.rated_power_kw * 40 \
                         + self.rng.normal(0, 2, n_samples)
        gearbox_temp = 55 + power / self.spec.rated_power_kw * 30 \
                       + self.rng.normal(0, 1.5, n_samples)
        vibration_rms = 0.5 + (rotor_rpm / 15) * 0.8 + self.rng.normal(0, 0.05, n_samples)
        pitch_angle = np.where(
            wind_speed > self.spec.rated_speed_ms,
            np.clip((wind_speed - self.spec.rated_speed_ms) * 2 + self.rng.normal(0, 0.5, n_samples), 0, 30),
            self.rng.normal(0, 0.3, n_samples)
        )
        nacelle_direction = (self.rng.normal(180, 15, n_samples)) % 360

        df = pd.DataFrame({
            "timestamp": timestamps,
            "turbine_id": self.spec.turbine_id,
            "wind_speed_ms": wind_speed,
            "rotor_rpm": rotor_rpm,
            "power_kw": power,
            "pitch_angle_deg": pitch_angle,
            "nacelle_direction_deg": nacelle_direction,
            "generator_temp_c": generator_temp,
            "gearbox_temp_c": gearbox_temp,
            "vibration_rms": vibration_rms,
            "ambient_temp_c": ambient_temp,
        })

        # Inject synthetic faults
        n_faults = int(n_samples * fault_fraction)
        fault_idx = self.rng.choice(n_samples, n_faults, replace=False)
        df.loc[fault_idx, "generator_temp_c"] += self.rng.uniform(20, 50, n_faults)
        df.loc[fault_idx, "vibration_rms"] += self.rng.uniform(1.0, 3.0, n_faults)
        df["is_fault"] = False
        df.loc[fault_idx, "is_fault"] = True

        return df.set_index("timestamp")


# ─────────────────────────────────────────────
# 3. PERFORMANCE METRICS
# ─────────────────────────────────────────────

class PerformanceAnalyzer:
    """Computes KPIs: AEP, capacity factor, availability, losses, etc."""

    def __init__(self, spec: TurbineSpec):
        self.spec = spec

    def capacity_factor(self, df: pd.DataFrame) -> float:
        """Ratio of actual energy to maximum possible energy over the period."""
        actual_kwh = (df["power_kw"] * (10 / 60)).sum()
        max_kwh = self.spec.rated_power_kw * len(df) * (10 / 60)
        return actual_kwh / max_kwh

    def availability(self, df: pd.DataFrame, downtime_col: str = "is_fault") -> float:
        """Fraction of time the turbine was available (not faulted)."""
        return 1 - df[downtime_col].mean()

    def aep_mwh(self, df: pd.DataFrame) -> float:
        """Annual Energy Production in MWh (scales to 8760 h if needed)."""
        hours = len(df) * 10 / 60
        energy_kwh = (df["power_kw"] * (10 / 60)).sum()
        return energy_kwh / 1000 * (8760 / hours)

    def wake_loss_estimate(
        self, upstream_df: pd.DataFrame, downstream_df: pd.DataFrame
    ) -> float:
        """Approximate wake loss as relative power deficit at similar wind speeds."""
        merged = pd.DataFrame({
            "ws": upstream_df["wind_speed_ms"],
            "p_up": upstream_df["power_kw"],
            "p_dn": downstream_df["power_kw"],
        }).dropna()
        merged = merged[(merged["ws"] > 4) & (merged["ws"] < 12)]
        if merged.empty:
            return 0.0
        return ((merged["p_up"] - merged["p_dn"]) / merged["p_up"]).clip(0).mean()

    def full_report(self, df: pd.DataFrame) -> dict:
        return {
            "turbine_id": df["turbine_id"].iloc[0],
            "capacity_factor_%": round(self.capacity_factor(df) * 100, 2),
            "availability_%": round(self.availability(df) * 100, 2),
            "aep_mwh": round(self.aep_mwh(df), 1),
            "mean_power_kw": round(df["power_kw"].mean(), 2),
            "p90_wind_speed_ms": round(np.percentile(df["wind_speed_ms"], 90), 2),
            "fault_events": int(df["is_fault"].sum()),
        }


# ─────────────────────────────────────────────
# 4. POWER CURVE ANALYSIS
# ─────────────────────────────────────────────

class PowerCurveAnalyzer:
    """
    Fits and compares measured vs reference power curves.
    Uses IEC 61400-12 binning methodology.
    """

    BIN_WIDTH = 0.5  # m/s bin width per IEC standard

    def bin_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate SCADA data into wind speed bins."""
        ws = df["wind_speed_ms"].values
        bins = np.arange(0, ws.max() + self.BIN_WIDTH, self.BIN_WIDTH)
        labels = bins[:-1] + self.BIN_WIDTH / 2
        df = df.copy()
        df["ws_bin"] = pd.cut(df["wind_speed_ms"], bins=bins, labels=labels)
        binned = df.groupby("ws_bin", observed=True)["power_kw"].agg(
            mean="mean", std="std", count="count"
        ).reset_index()
        binned["ws_bin"] = binned["ws_bin"].astype(float)
        return binned.dropna()

    @staticmethod
    def _logistic(x, L, k, x0):
        """4-parameter logistic power curve model."""
        return L / (1 + np.exp(-k * (x - x0)))

    def fit_curve(self, binned: pd.DataFrame) -> dict:
        """Fit a logistic model to the binned power curve."""
        x = binned["ws_bin"].values
        y = binned["mean"].values
        try:
            popt, pcov = curve_fit(
                self._logistic, x, y,
                p0=[y.max(), 0.5, 8.0],
                bounds=([0, 0, 0], [y.max() * 1.5, 5, 20]),
                maxfev=5000
            )
            y_pred = self._logistic(x, *popt)
            return {
                "params": {"L": popt[0], "k": popt[1], "x0": popt[2]},
                "r2": r2_score(y, y_pred),
                "mae_kw": mean_absolute_error(y, y_pred),
                "fitted_fn": lambda ws: self._logistic(np.asarray(ws), *popt),
            }
        except RuntimeError:
            return {}

    def performance_ratio(
        self,
        df: pd.DataFrame,
        reference_curve_fn,
    ) -> pd.Series:
        """Per-sample ratio of actual to reference power output."""
        ref = reference_curve_fn(df["wind_speed_ms"].values)
        ref = np.where(ref < 1, np.nan, ref)
        return pd.Series(df["power_kw"].values / ref, index=df.index, name="perf_ratio")


# ─────────────────────────────────────────────
# 5. ANOMALY DETECTION
# ─────────────────────────────────────────────

class AnomalyDetector:
    """
    Multi-signal anomaly detection combining:
      - Isolation Forest (unsupervised)
      - Statistical control charts (CUSUM)
      - Vibration frequency domain analysis
    """

    FEATURES = [
        "wind_speed_ms", "power_kw", "rotor_rpm",
        "generator_temp_c", "gearbox_temp_c", "vibration_rms",
    ]

    def __init__(self, contamination: float = 0.02):
        self.contamination = contamination
        self.iso_forest = IsolationForest(contamination=contamination, random_state=42, n_jobs=-1)
        self.scaler = StandardScaler()
        self._fitted = False

    def fit(self, df: pd.DataFrame) -> "AnomalyDetector":
        X = df[self.FEATURES].dropna()
        Xs = self.scaler.fit_transform(X)
        self.iso_forest.fit(Xs)
        self._fitted = True
        return self

    def predict(self, df: pd.DataFrame) -> pd.Series:
        """Return boolean anomaly labels (True = anomaly)."""
        if not self._fitted:
            raise RuntimeError("Fit the detector first.")
        X = df[self.FEATURES].ffill()
        Xs = self.scaler.transform(X)
        scores = self.iso_forest.decision_function(Xs)
        labels = self.iso_forest.predict(Xs)  # -1 = anomaly, 1 = normal
        return pd.Series(labels == -1, index=df.index, name="anomaly"), \
               pd.Series(scores, index=df.index, name="anomaly_score")

    @staticmethod
    def cusum(series: pd.Series, k: float = 0.5, h: float = 5.0) -> pd.Series:
        """
        CUSUM (Cumulative Sum) control chart for detecting mean shifts.
        k = allowance (slack) parameter; h = decision threshold.
        """
        mu = series.mean()
        sigma = series.std()
        if sigma == 0:
            return pd.Series(np.zeros(len(series)), index=series.index, name="cusum")
        z = (series.values - mu) / sigma
        S_plus = np.zeros(len(z))
        S_minus = np.zeros(len(z))
        for i in range(1, len(z)):
            S_plus[i] = max(0, S_plus[i - 1] + z[i] - k)
            S_minus[i] = max(0, S_minus[i - 1] - z[i] - k)
        alarms = (S_plus > h) | (S_minus > h)
        return pd.Series(alarms, index=series.index, name="cusum_alarm")

    @staticmethod
    def vibration_fft_features(vibration: np.ndarray, fs: float = 1.0) -> dict:
        """
        Power Spectral Density via Welch's method.
        Returns dominant frequency and spectral kurtosis (fault indicator).
        """
        freqs, psd = welch(vibration, fs=fs, nperseg=min(256, len(vibration)))
        dominant_freq = freqs[np.argmax(psd)]
        # Spectral kurtosis approximation: kurtosis of PSD
        spectral_kurt = stats.kurtosis(psd)
        total_power = np.trapezoid(psd, freqs)
        return {
            "dominant_freq_hz": dominant_freq,
            "spectral_kurtosis": spectral_kurt,
            "psd_total_power": total_power,
        }


# ─────────────────────────────────────────────
# 6. PREDICTIVE MAINTENANCE
# ─────────────────────────────────────────────

class PredictiveMaintenance:
    """
    Predicts Remaining Useful Life (RUL) using a gradient boosted regressor
    trained on rolling statistical features of sensor signals.
    """

    SENSOR_COLS = ["generator_temp_c", "gearbox_temp_c", "vibration_rms"]
    WINDOWS = [6, 12, 72]  # look-back windows in samples (10-min intervals)

    def __init__(self):
        self.model = GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05,
            max_depth=4, subsample=0.8, random_state=42
        )
        self.scaler = StandardScaler()
        self._feature_cols: list[str] = []

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        feats = {}
        for col in self.SENSOR_COLS:
            for w in self.WINDOWS:
                feats[f"{col}_mean_{w}"] = df[col].rolling(w, min_periods=1).mean()
                feats[f"{col}_std_{w}"] = df[col].rolling(w, min_periods=1).std().fillna(0)
                feats[f"{col}_max_{w}"] = df[col].rolling(w, min_periods=1).max()
        feats["wind_speed_ms"] = df["wind_speed_ms"]
        feats["power_kw"] = df["power_kw"]
        return pd.DataFrame(feats, index=df.index)

    def _synthetic_rul(self, df: pd.DataFrame) -> np.ndarray:
        """Create synthetic RUL labels: time-to-next-fault in samples."""
        n = len(df)
        rul = np.full(n, n, dtype=float)
        fault_mask = df["is_fault"].values
        fault_indices = np.where(fault_mask)[0]
        for idx in fault_indices:
            window = np.arange(max(0, idx - 144), idx + 1)  # 24h lookback
            rul[window] = np.maximum(idx - window, 0)
        return rul

    def fit(self, df: pd.DataFrame) -> "PredictiveMaintenance":
        X = self._engineer_features(df).fillna(0)
        y = self._synthetic_rul(df)
        self._feature_cols = X.columns.tolist()
        Xs = self.scaler.fit_transform(X)
        self.model.fit(Xs, y)
        return self

    def predict_rul(self, df: pd.DataFrame) -> pd.Series:
        """Predict Remaining Useful Life (in 10-min intervals) for each sample."""
        X = self._engineer_features(df)[self._feature_cols].fillna(0)
        Xs = self.scaler.transform(X)
        rul_pred = self.model.predict(Xs)
        return pd.Series(np.clip(rul_pred, 0, None), index=df.index, name="rul_pred_10min")

    def feature_importance(self) -> pd.Series:
        imp = pd.Series(
            self.model.feature_importances_,
            index=self._feature_cols
        ).sort_values(ascending=False)
        return imp


# ─────────────────────────────────────────────
# 7. WIND FARM CLUSTERING
# ─────────────────────────────────────────────

class FarmAnalyzer:
    """
    Cluster turbines by performance profile to identify outliers
    and group by operational similarity.
    """

    def __init__(self, n_clusters: int = 3):
        self.n_clusters = n_clusters
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)

    def cluster_turbines(self, summaries: list[dict]) -> pd.DataFrame:
        """
        summaries: list of dicts from PerformanceAnalyzer.full_report()
        Returns DataFrame with cluster assignments.
        """
        df = pd.DataFrame(summaries)
        feature_cols = ["capacity_factor_%", "availability_%", "mean_power_kw"]
        X = df[feature_cols].fillna(0)
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        df["cluster"] = self.kmeans.fit_predict(Xs)
        df["distance_to_centroid"] = np.min(
            self.kmeans.transform(Xs), axis=1
        )
        return df.sort_values("distance_to_centroid", ascending=False)


# ─────────────────────────────────────────────
# 8. ENVIRONMENTAL CORRECTION
# ─────────────────────────────────────────────

def air_density(temp_c: float, pressure_pa: float = 101325, rh: float = 0.5) -> float:
    """
    Compute moist air density (kg/m³).
    temp_c: ambient temperature (°C)
    pressure_pa: barometric pressure (Pa)
    rh: relative humidity (0–1)
    """
    T = temp_c + 273.15
    Psat = 611.2 * np.exp(17.67 * temp_c / (temp_c + 243.5))  # Magnus formula
    Pv = rh * Psat
    Pd = pressure_pa - Pv
    Rd, Rv = 287.058, 461.495
    return Pd / (Rd * T) + Pv / (Rv * T)


def correct_power_for_density(
    power_kw: np.ndarray,
    actual_density: np.ndarray,
    ref_density: float = 1.225,
) -> np.ndarray:
    """Scale measured power to reference air density."""
    return power_kw * (ref_density / actual_density)


# ─────────────────────────────────────────────
# 9. DEMO / MAIN
# ─────────────────────────────────────────────

def run_demo():
    print("=" * 60)
    print("  Wind Turbine Analytics Suite — Demo")
    print("=" * 60)

    # -- Setup
    spec = TurbineSpec(
        turbine_id="WTG-001",
        rated_power_kw=2000,
        rotor_diameter_m=90,
        hub_height_m=80,
    )

    # -- Simulate 6 months of SCADA data
    print("\n[1] Simulating SCADA data …")
    sim = SCADASimulator(spec, seed=7)
    df = sim.generate(n_samples=26280)   # ~6 months
    print(f"    Shape: {df.shape} | Faults injected: {df['is_fault'].sum()}")

    # -- Performance KPIs
    print("\n[2] Performance KPIs")
    perf = PerformanceAnalyzer(spec)
    report = perf.full_report(df)
    for k, v in report.items():
        print(f"    {k:<30} {v}")

    # -- Power curve
    print("\n[3] Power Curve Analysis")
    pca = PowerCurveAnalyzer()
    binned = pca.bin_data(df)
    fit = pca.fit_curve(binned)
    if fit:
        print(f"    Logistic fit R²  : {fit['r2']:.4f}")
        print(f"    Fit MAE (kW)      : {fit['mae_kw']:.2f}")
        print(f"    Model params      : {fit['params']}")
        # Performance ratio (first 1000 samples)
        pr = pca.performance_ratio(df.head(1000), fit["fitted_fn"])
        print(f"    Mean perf. ratio  : {pr.mean():.3f}  (1.0 = reference)")

    # -- Anomaly detection
    print("\n[4] Anomaly Detection")
    detector = AnomalyDetector(contamination=0.02)
    detector.fit(df)
    anomalies, scores = detector.predict(df)
    print(f"    Flagged anomalies : {anomalies.sum()} / {len(df)}")
    cusum_alarms = AnomalyDetector.cusum(df["generator_temp_c"])
    print(f"    CUSUM alarms (gen. temp) : {cusum_alarms.sum()}")

    # Vibration FFT on first 288 samples (2 days)
    vib_feats = AnomalyDetector.vibration_fft_features(
        df["vibration_rms"].values[:288], fs=1 / 600
    )
    print(f"    Vibration FFT     : {vib_feats}")

    # -- Predictive maintenance
    print("\n[5] Predictive Maintenance (RUL)")
    pm = PredictiveMaintenance()
    pm.fit(df)
    rul = pm.predict_rul(df)
    print(f"    Median RUL (10-min intervals) : {rul.median():.0f}")
    print(f"    Min RUL detected              : {rul.min():.0f}")
    top_features = pm.feature_importance().head(5)
    print("    Top 5 features:")
    for feat, imp in top_features.items():
        print(f"      {feat:<40} {imp:.4f}")

    # -- Environmental correction
    print("\n[6] Air Density & Power Correction")
    temps = df["ambient_temp_c"].values
    rho = np.vectorize(air_density)(temps)
    corrected_power = correct_power_for_density(df["power_kw"].values, rho)
    print(f"    Mean air density       : {rho.mean():.4f} kg/m³")
    print(f"    Mean raw power (kW)    : {df['power_kw'].mean():.2f}")
    print(f"    Mean corrected power   : {corrected_power.mean():.2f}")

    # -- Farm clustering (mock multi-turbine)
    print("\n[7] Wind Farm Clustering (synthetic multi-turbine)")
    summaries = []
    for tid, seed in [("WTG-001", 7), ("WTG-002", 13), ("WTG-003", 21), ("WTG-004", 99)]:
        s = TurbineSpec(tid, 2000, 90, 80)
        d = SCADASimulator(s, seed=seed).generate(n_samples=5000)
        summaries.append(PerformanceAnalyzer(s).full_report(d))
    farm = FarmAnalyzer(n_clusters=2)
    clustered = farm.cluster_turbines(summaries)
    print(clustered[["turbine_id", "capacity_factor_%", "availability_%", "cluster"]].to_string(index=False))

    print("\n" + "=" * 60)
    print("  Demo complete.")
    print("=" * 60)


if __name__ == "__main__":
    run_demo()
