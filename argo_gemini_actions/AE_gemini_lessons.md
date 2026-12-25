# Antigravity Lessons Learned — ArgoEBUSAnalysis (formerly Gemini CLI, discontinued 2026-08-30)

## 2026-04-11: FX2 High-Res Temporal Run (t10_0) Diagnosis

### 1. Source Layer (150-400m) Regression
- **Finding:** The tight `californiav2` domain (130W–115W) is insufficient for the Source Layer.
- **Root Cause:** Domain clipping of float trajectories at depth. Narrow features like the California Undercurrent (CUC) require either higher float density or wider longitudinal bounds to stabilize the GPR kernel.
- **Action:** Define `californiav3` based on the 26-year float census to identify a high-density "Golden Age" sub-region.

### 2. Temporal Scale (scale_time_bin) Saturation
- **Finding:** `scale_time_bin` consistently hits the 45-day upper bound in Skin and Source layers.
- **Conclusion:** Ocean memory at these depths likely exceeds the 45-day window width.
- **Action:** Widen `time_ls_bounds_days` to (15.0, 60.0) or (15.0, 90.0) for deeper layers to allow the optimizer to find the true physical correlation time.

### 3. Background Layer (500-1000m) Stationarity Violation (Sep 2015)
- **Finding:** Z-score spike of 18.73 at window 6102.5.
- **Conclusion:** Confirmed as a stationarity violation caused by the **Pacific Blob** onset. The GP accurately fits the temperature anomaly (low RMSRE) but drastically underestimates the uncertainty during this extreme, non-stationary event.
- **Action:** Flag this window as a physical outlier/event. No change to kernel required as Z-score returned to ~1.0 in subsequent windows.

### 4. Coastal Distance Feature
- **Action:** Implemented `calculate_dist_to_coast` using Cartopy and KDTree. Integrated into the preprocessing pipeline (`01_ae_cloud_ingestion.py`, `02_ae_cloud_run.py`, and `ebus_core/argoebus_thermodynamics.py`).
- **Goal:** Provide a physical coordinate for distance from coast to improve future ML/XGBoost modeling of coastal upwelling.

## 2026-07-07: Reminder — Use Statistical Tests to Gauge Progress

- **REMINDER: USE STATISTICAL TESTS TO GAUGE PROGRESS.**
- **Finding:** Comparing kernel variants (e.g. Gibbs vs Matern 5/2) by eyeballing median/max RMSRE deltas in the audit CSV overstates confidence — rolling windows overlap (`step_size_days` < `window_size_days`), so per-window RMSRE values are autocorrelated, not independent samples.
- **Action:** When judging whether a pipeline change (kernel, window size, noise floor, etc.) actually improved results, use a paired significance test that accounts for the overlap — Diebold-Mariano test (HAC/Newey-West variance) on the per-window RMSRE differential, not a plain paired t-test/Wilcoxon and not raw summary-stat comparison.

## 2026-10-08: Rossby Radius & MLD Decoupling — Do Not Substitute MLD for Two-Layer $H_1$

- **Physical Lesson:** In the physical oceanography of baroclinic modes (Flierl 1978, Gill 1982, Chelton et al. 1998), the first baroclinic mode $c_1$ represents whole-water-column displacement of the main permanent thermocline ($\sim 200\text{--}300\text{ m}$ in the CCS), NOT the surface atmospheric mixed layer ($h_{mld} \sim 20\text{--}50\text{ m}$).
- **The Pitfall:** Setting $H_1 = h_{mld}$ in $c_1 = \sqrt{g' H_1}$ causes a mathematical and physical collapse: $c_1$ drops from $\sim 2.2\text{ m/s}$ to $\sim 0.2\text{--}0.8\text{ m/s}$, underestimating $R_d$ by 3–10×.
- **Action for Pipeline:** Never couple the derivation of $R_d = c_1 / f$ to the fragile detection of surface mixed layer depth $h_{mld}$. Compute $c_1$ directly from the continuous $N^2(z)$ profile via the Sturm-Liouville vertical-mode eigenvalue problem (or WKB integral). Reserve MLD detection strictly as an independent diagnostic for boundary-layer dynamics and air-sea interaction.

