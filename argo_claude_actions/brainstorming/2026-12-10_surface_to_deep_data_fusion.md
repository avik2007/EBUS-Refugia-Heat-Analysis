# Discussion topic: estimate the deep ocean from near-surface data, Argo corrects

**Status:** discussion topic, saved 2026-12-10 at the user's request. Not a plan, not approved, nothing built.
Todo: [57290d5] (comes after the user's evaluation audit [e98c09c] and the Docker + uv branch decisions [c55b151]).
Earlier version of the same idea: todo [5890881] "Future data sources: Argo + OISST + CUGN hybrid" (user, 2026-10-26), with leads listed below.
Science calls stay with the user and Antigravity; this page records the idea and the questions, not answers.

---

## Why (user, 2026-12-10)

> "Argo on its own is proving difficult."
> "ECCO combines satellites, floats, and other data. I've only been using Argo. I think it's time I looped in some other sources of data. SCCOOS gliders. Coastal buoys. Anything public. We talked about OISST a while ago."
> "The focus remains - guess at the deep ocean temperature and potentially other features. But I think it's time we stopped playing the sparse data game with this level of sparsity."

Sparsity on record (casts reaching 1000 dbar, California region): 2015 has 2,291 casts; typical years about half that; 2002-2006 a quarter or less.

## The idea (user's words)

> "Train a model on Argo data using surface satellites, gliders, and other data types as input. Basically, estimate the deep from what happens near the surface, and use the available argo to supplement and correct. Still GPR potentially, but we have a ton more information at the top of the water column. Even if the grid is coarse like ECCO, it's likely more regular than ours. If we can match the top perfectly, that's more accuracy than we have at any layer."

Claude's playback: Argo profiles are the training targets. Inputs are the dense near-surface data. The model predicts deep temperature from the surface; Argo then corrects the prediction where floats exist. Goal unchanged: layer trends, Source (150-400 m) vs Background (500-1000 m).

## Candidate data sources

Named by the user: SCCOOS gliders, coastal buoys, OISST, "anything public".
Leads already on file in [5890881]: DBCP drifting buoys (user 2026-11-03), ship hydrography (AGU plan, `ae_plans/2026-10-15_agu2026_poster_story_and_work_plan.md:51`), seismic ocean thermometry from Jorn Callies (user 2026-11-03).
Named by Claude 2026-12-10: CalCOFI ship casts, World Ocean Database ship CTD casts, satellite sea-surface height, and reanalyses (ECCO, GLORYS12, the UCSC California Current ROMS reanalysis).

Facts below are from Claude's memory, NOT checked against source pages. Verify each before planning.

| Source | What it gives | Reach | Note |
|---|---|---|---|
| OISST v2.1 (NOAA) | daily SST, about 25 km grid, 1981-present | surface | via ERDDAP (todo [d6a356b]) |
| SCCOOS / CUGN Spray gliders | T, S profiles on CalCOFI lines 66.7, 80, 90, since about 2006 | to about 500 m | Skin + Source, not Background. Likely the same data as CUGN |
| CalCOFI ship casts | T, S, quarterly, Southern California, since 1949 | to about 500 m | long record |
| World Ocean Database | ship CTD and bottle casts, gliders, moorings | varies, some to 1000 m+ | mixed quality |
| Coastal / NDBC moored buoys | SST, winds, air-sea fluxes | surface | few subsurface sensors |
| DBCP drifting buoys | SST, surface pressure, surface currents | surface | no subsurface profiles (verify) |
| Satellite sea-surface height | sea-level anomaly, daily | surface | tracks heat in the water column below (steric height) |
| ECCO V4 | full ocean state, model + data | full depth | cells about 100 km; has assimilated every Argo float |
| GLORYS12 (Copernicus) | full ocean state, model + data | full depth | cells about 8 km; has assimilated Argo |
| UCSC CCS ROMS reanalysis | California Current state, model + data | full depth | cells about 10 km |
| Seismic thermometry (Callies) | path-averaged temperature change | depth-weighted | long paths; unknown if any cross our region |

## Prior art

- Copernicus ARMOR3D (Guinehut et al. 2012): regresses subsurface T and S from satellite sea-surface height and SST, then blends in-situ casts by optimal interpolation. Closest match to the user's idea. Read it first.
- ECCO: dynamical model fitted to all data (adjoint method). The user wants the data mix, not the machinery.
- Lyman & Johnson 2014 (J. Climate 27, 1946-1958): the baseline used to fill gaps changes the trend. Same issue as the realistic prior mean [5ed1d26].
- AGU plan 2026-10-15 line 51: "Other inputs plug in as GP covariates or co-kriging".

## Things to settle in the brainstorm (raised by Claude, not decided)

1. **The stealth signal versus a surface predictor.** A model that predicts the deep from the surface only sees deep warming that shows at the surface. The hypothesis is warming that has NOT surfaced. So the trend may have to live in the Argo correction step (the part the surface cannot explain). How to keep that step honest is the central design question, and a science call.
2. **Leave-one-float-out still mandatory** (user hard ruling). ~~Satellite, glider, buoy and ship inputs contain no Argo, so holding out a float stays clean.~~ CORRECTED 2026-12-25: not true for OISST, which takes in Argo from January 2016 (see "Verified 2026-12-25"). Reanalysis inputs (ECCO, GLORYS, ROMS) already assimilated every float, so a held-out float is not unseen. Using them breaks the test unless they are only a prior or scoring avoids them.
3. **Depth reach.** Gliders and CalCOFI stop near 500 m. The Background layer (500-1000 m) gets only Argo, ship CTDs and whatever satellite height carries. The surface link is weakest exactly where the baseline layer sits.
4. **Resolution.** The California Undercurrent is tens of km wide and hugs the slope. A 100 km grid (ECCO) cannot resolve it; a regular grid still helps offshore.
5. **Model family.** Options named so far: surface fields as GP covariates; a mean function from the surface fields with the GP on residuals; co-kriging; a separate regression then GP on Argo residuals (ARMOR3D style). Not compared yet.
6. **Cost.** More data means bigger GP fits (cubic in rows). The skgp sparse-GP evaluation [2466d45] becomes more relevant.
7. **Line sampling.** Gliders sample three fixed lines densely; weighting against floats and the line bias in a GP fit were open questions in [5890881].

## Open questions for the user

- Output: gridded temperature per layer over 2002-2025, then layer trends? Spice or salinity too?
- Which inputs come first (OISST and gliders were the earlier picks)?
- Region: California only, or the other EBUS (Humboldt, Canary, Benguela) later?
- Does the stealth question shape the model (point 1), and does Antigravity weigh in first?

## Connects to

Layer trends [48a9316]; Matern vs Gibbs vs Rossby in other years [6b2f0d1]; realistic prior mean [5ed1d26]; Gaussian mixture profile classes [0ed146c]; meet John Lyman [987a93e]; skgp [2466d45]; SST cross-validation [d6a356b]; earlier hybrid idea [5890881].

---

## Verified 2026-12-25 (Claude; read from the source unless marked)

**1. OISST v2.1 contains Argo from January 2016.** Huang et al. 2021 (J. Climate 34, 2923-2939), section 2 and Table 1: Argo readings above 5 m enter from January 2016, and also help correct the satellite bias. Through December 2015 it equals v2.0, which has no Argo. So with OISST as an input, leave-one-float-out is clean through 2015 and slightly leaky after. Size of the leak in our region: not measured.
https://repository.library.noaa.gov/view/noaa/33412

**2. ESA SST CCI v3 is the cleaner surface input.** Embury et al. 2024 (Scientific Data): the daily gap-filled analysis "does not ingest any in situ data". Grid 0.05 deg, about 5 km. 1980-2021, with an interim extension from 2022. Caveats: some NOAA satellite sensors were harmonised against in situ data, and a global adjustment applies up to end-1996. Whether the 2022+ extension is equally independent: not checked.
https://pmc.ncbi.nlm.nih.gov/articles/PMC10980736

**3. ARMOR3D already does "deep from surface, Argo corrects".** Guinehut et al. 2012 (Ocean Science 8, 845-857), global numbers for 2009, a year kept out of the regression:
- Sea level + SST recover 50% to 30% of the temperature signal at depth, compared with using climatology. Salinity: 20-30%.
- Sea level (as 0-1500 m dynamic height) correlates above 0.6 with temperature from 100 to 1500 m at mid-latitudes.
- SST correlates well down to about 400 m, sometimes deeper, mainly in winter at mid-latitudes where the mixed layer is deepest. In their Southern Ocean test SST added skill to 900 m, mostly near the surface.
- At mid to high latitudes only 20-70% of the satellite height signal belongs to the upper 1500 m, so it must be converted before use. They fit that conversion with Argo, so in our setup it must be refitted without the held-out float.
https://os.copernicus.org/articles/8/845/2012/os-8-845-2012.pdf

**What this means for the design (Claude's reading, for the user to judge):** SST alone mostly informs the Skin layer. Sea level is the surface input with a real link to the Source and Background depths. Even both together leave half or more of the deep signal unexplained, and warming that has not surfaced would sit in that part. It also changes sea level, so sea level may still carry some of it.

**4. Gliders.** California Underwater Glider Network page: Spray gliders on lines 66.7, 80 and 90, surface to 500 m, 2005-present, 10 m bins, NetCDF and ERDDAP. Catalogue entries also show a newer line 56. Covers Skin and Source, not Background. https://spraydata.ucsd.edu/projects/CUGN

**5. CalCOFI ship casts.** NOAA ERDDAP `siocalcofiHydroCast` and `siocalcofiHydroBottle`: 1949 to 2021, quarterly. Bottle depths go down to 5351 m, so some casts are deeper than the "about 500 m" above; how many reach 1000 m is not checked. https://coastwatch.pfeg.noaa.gov/erddap/info/siocalcofiHydroBottle/index.html

**6. GLORYS12.** 1/12 deg, 1993 to 2025, assimilates satellite height, SST and in situ T/S profiles (Lellouche et al. 2021); a secondary source names Argo. The warning about breaking leave-one-float-out stands. https://www.frontiersin.org/articles/10.3389/feart.2021.698876

**7. Layer-trend literature, first item only.** Meinvielle & Johnson 2013 (JGR Oceans 118, 6687-6703), from abstract-level summaries: ship data show the undercurrent core getting warmer and saltier on density surfaces, 1980-2012, tied to more equatorial water. That is trend evidence at fixed DENSITY, not heat content at fixed DEPTH, which supports looking at spice next to heat content. The audit itself [939789a] is not done.

**Still unverified:** sea-level product details and any Argo use in it, NDBC and DBCP buoys, World Ocean Database, ECCO, UCSC ROMS, seismic thermometry.
