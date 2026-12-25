# Research Request: Robust Mixed-Layer & Pycnocline Depth from Argo for the Rossby-Radius Kernel

**Date:** 2026-10-08  
**Origin:** Claude / User Handoff  
**Assigned To:** Antigravity (Science Reviewer / Architectural Lead)  
**Target Branch:** `feat/rossby_deform_radius_gp`  
**Status:** Answered / Completed in `ae_plans/agy_research_reports/2026-10-08_argo_mld_pycnocline_and_baroclinic_modes_rossby_radius_review.md`  

---

## 1. Context & Motivation

To replace the unstable distance-to-coast parameter ($d_0$) in the Gibbs GPR kernel, the project designed a Rossby deformation radius kernel:
$$R_d = \frac{c_1}{f}$$
The initial formulation required an upper-layer thickness $H_1$ for a two-layer $c_1$ approximation ($c_1 = \sqrt{g' H_1 H_2 / (H_1 + H_2)}$) or a pycnocline depth $z_p$ from a $\text{sech}^2 / \tanh$ fit.

However, an inaccurate or unstable $H_1$ directly corrupts $c_1$, $R_d$, and the GPR covariance.

---

## 2. What Was Tried (2015 Pull, 2,170 QC Profiles, Lenient QC 1|2) & What Failed

1. **Threshold MLD (de Boyer Montégut $0.03\text{ kg/m}^3$ at 10 dbar ref; shallowest ref; $0.125\text{ kg/m}^3$; $0.2^\circ\text{C}$):**
   * Medians ranged from 30 to 43 dbar.
   * Fragile on weak-gradient and barrier-layer profiles.
   * Worst case (e.g. float 5904021, cycle 153): $\sigma_0 = 24.014$ at 10 dbar, $24.044$ at 31 dbar (threshold trips), $24.057$ at 84 dbar, then sharp step $24.11$ at 88.6 dbar $\to 24.36$ at 90 dbar. Our threshold algorithm reports 31 dbar, whereas Holte hybrid reports 86 dbar.
   * On inverted profiles (e.g. 5903601/119, T/S compensated), the threshold trips on the inversion.
2. **Holte et al. (2017) Comparison:**
   * $93.5\%$ of matched profiles agree within $\sim 1\text{ dbar}$.
   * However, their own `da_mld` (hybrid) and `dt_mld` (threshold) disagree on weak-gradient profiles (e.g. 4901632/86: `da` 10.6, `dt` 42.8, visual step $\approx 58\text{ dbar}$).
3. **Maximum $N^2$ Depth ($Z$ shallower than 300 dbar):**
   * Sensitive to vertical sampling intervals and discrete differentiation noise in CTD data.
4. **Single $\tanh$ Fit to $\sigma_\theta$ Over Top 300 dbar:**
   * **Failed to isolate the step.** While 86.8% passed the initial quality gate, the median width parameter $\delta$ expanded to $69\text{ dbar}$, $\Delta \sigma \approx 2.5\text{ kg/m}^3$, and $z_p \approx 92\text{ dbar}$ (23 dbar below $Z$, 48 dbar below threshold MLD).
   * It fit the entire top-300 m permanent thermocline ramp rather than the sharp mixed-layer base step.

---

## 3. Core Questions Submitted to Antigravity

* **(Q1) Two-Layer Equivalent Depth:** For a two-layer $c_1$ (and then $R_d$), is $H_1$ the sharp pycnocline/mixed-layer-base depth, or is the thermocline center (what the 300-dbar tanh gave, $\sim 92\text{ dbar}$ median) the physically correct equivalent depth? Which one does foundational physical oceanography literature ([Chelton et al. 1998](https://doi.org/10.1175/1520-0485(1998)028<0433:GVOTFB>2.0.CO;2), [Houry et al. 1987](https://doi.org/10.1175/1520-0485(1987)017<1619:BVFARR>2.0.CO;2), [Flierl 1978](https://doi.org/10.1016/0377-0265(78)90002-7), [Gill 1982](https://www.sciencedirect.com/book/9780122835223/atmosphere-ocean-dynamics)) use for first baroclinic $c_1$?
* **(Q2) Continuous Vertical Modes vs. Two-Layer in an EBUS:** In an Eastern Boundary Upwelling System with a prominent California Undercurrent (CUC) and strong upwelling, is a single-step two-layer model even appropriate, or should $c_1$ come from the full vertical-mode problem (Sturm-Liouville eigenvalue on $N^2(z)$, WKB approximation $c_1 = \frac{1}{\pi}\int N\,dz$) and skip $H_1$ entirely? What is gained or lost?
* **(Q3) Robust Pycnocline / MLD Algorithms:** If we do need an explicit depth, which published method is most robust on weak-gradient / barrier-layer / inverted Argo profiles: Holte & Talley (2009) hybrid, maximum-curvature / split-and-merge ([Lorbacher et al. 2006](https://doi.org/10.1029/2003JC002157)), Chu & Fan ([2010](https://doi.org/10.1175/2010JTECHO804.1), [2011](https://doi.org/10.1007/s10872-011-0019-2)), $\tanh$ + linear background ([Ji et al. 2025](https://doi.org/10.1007/s10236-025-01726-y)), or two-$\tanh$?
* **(Q4) Density vs. Temperature vs. Layer Boundaries:** Should a mixed-layer definition for this project follow density, temperature, or a barrier-layer-aware criterion, given our three target layers: Skin ($0\text{--}100\text{ m}$), Source ($150\text{--}400\text{ m}$), and Background ($500\text{--}1000\text{ m}$)?
