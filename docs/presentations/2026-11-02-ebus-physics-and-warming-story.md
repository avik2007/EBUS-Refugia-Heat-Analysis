# EBUS physics and warming story, for talks

**Recorded:** 2026-11-02, from the user's own framing. Use this as the opening story in any future talk on the project.
**Status:** story recorded as stated. Sources checked below. Items under "Check before presenting" are still open.

---

## The story

### 1. Gyre scale: why eastern and western boundaries differ
- A wind-forced QG model is enough: 1 or 2 layers, Coriolis, no-slip walls.
- Sverdrup balance in the interior: `beta V = curl(tau) / rho`.
- This explains a top-layer current. It does not explain the undercurrent.

### 2. Coast scale: upwelling sets the California Current
1. Wind blows alongshore and equatorward.
2. Coriolis (`f = 2 Omega sin(lat)`) turns the Ekman transport to the right of the wind, which is offshore. `M = tau / (rho f)`.
3. Offshore transport drives upwelling at the coast.
4. Upwelling, connected to the shelf, tilts the pycnocline. This sets up a cross-shore pressure gradient: pressure rises offshore, so the pressure force points onshore.
5. The main California Current, alongshore and southward, is the geostrophic balance with that gradient: `f v = (1/rho) dp/dx`.

### 3. Below it: the California Undercurrent
- A poleward flow under the equatorward current. This is the project's proposed path for subsurface heat.
- The mechanism is tied to the shelf and upwelling. **Not fully understood yet by us.**
- A 2-layer analytical model gives some intuition. Papers from the 1980s and 1990s cover it.

### 4. Warming: why the surface is not the whole story
- Jeevanjee (2023) two-box model: the mixed layer responds in about **3 years**, the deep ocean in about **700 years**.
- Upwelled water comes from below the mixed layer.
- Winds have not clearly weakened, yet California's cool coastal footprint has shrunk in fall everywhere, and in summer in central and equatorward California. Wind alone doesn't explain that.
- Candidates: warmer source water, stronger stratification, surface heat flux, the 2014-16 heatwave, offshore warming, advection from the south.
- Our hypothesis: water below the mixed layer is warming far faster than expected.
- **So test it, with Argo.** Argo measures two of the candidates directly: source water and stratification. Three layers: Skin 0-100 m, Source 150-400 m, Background 500-1000 m.

---

## Verbatim, as the user stated it

> Physics of EBUS regions: Sverdrup balance explains eastern and western boundary. Two layer or 1 layer set up. Coriolis force. No slip boundary. QG forced by wind stress is all it takes to see this. But that explains a top layer current. CCS region also has the Under currenet, which goes north. That occurs because of the shelf and upwelling. The EBUS near surface southward current is pushed by wind, which is deflected alongshore equatorward by the coriolis force. This drives offshore velocity (coriolis deflection, v \cross \2 \omega sin \latitude). That drives upwelling by the coast. The upwelling, connected to the shelf, creates a tilt in the pycnocline, and thus an offshore pressure gradient. The main CCS, alongshore southward, ends up being the consequence of geostrophic balance with that pressure gradient. The undercurrent happens because of the shelf. Don't fully understand that yet. But you can get some intuition about this from a 2 layer analytical model. There's papers from the 80's and 90's that talk more about it. THIS IS A KEY PART OF THE STORY WHEN TALKING ABOUT THIS IN THE FUTURE. ALSO KEY, the story with warming, according to Jevanjee's pedagogical blackboard paper. The simple story is that the timescale of warming in the mixing layer is something like 3 years, and the deep waters have a timescale of 700 years. The fact that upwelling brings warm water and doesn't lead to SST anomalies anymore, means that below the mixing layer, water is likely warming waaay faster than expected. So let's test it. With ARGO.

---

## Sources checked

**Jeevanjee, N., 2023: Climate sensitivity from radiative-convective equilibrium: A chalkboard approach. *Am. J. Phys.*, 91, 731-745.** [doi:10.1119/5.0135727](https://doi.org/10.1119/5.0135727). Read directly, Sec. VII.A, pp. 739-740.

| Quantity | Value in paper | Note |
|---|---|---|
| Mixed-layer timescale, Eq. 36 | `tau_ml = rho C h_ml / (gamma + abs(lambda))`, about 3 yr | Reproduced: 3.17 yr |
| Deep timescale, Eq. 37 | `tau_d = rho C h_d (gamma + abs(lambda)) / (gamma abs(lambda))`, about 700 yr | Reproduced: 696 yr |
| Mixed-layer depth | `h_ml` about 50 m | |
| Deep box depth | `h_d` about 2500 m, global average | |
| Heat uptake efficiency | `gamma` about 0.7 W/m2/K | |
| Feedback | `lambda` about 1.3 W/m2/K | |

The reproduction assumes `rho C` = 4e6 J/m3/K. The paper's numbers are global means. The author also says the two-box model is "by no means canonical", since three-box and diffusive models are also used.

**McCreary, J. P., P. K. Kundu, and S.-Y. Chao, 1987: On the dynamics of the California Current system. *J. Mar. Res.*, 45(1).** [Link](https://elischolar.library.yale.edu/journal_of_marine_research/1840). Abstract only, full paper not read.

**To confirm, cited from memory, search did not verify:** McCreary 1981 (linear stratified model of the coastal undercurrent, *Phil. Trans. R. Soc. A*); Philander and Yoon 1982 (*JPO*); Suginohara 1982 (shelf-slope undercurrent, *JPO*).

---

## Wind and the cold anomaly

Literature check, 2026-11-02. Question: have winds weakened, and does that explain the weaker cold anomaly?

**Answer:** long-term California Current winds have not clearly weakened. Trends are up or flat, depending on latitude, period, and dataset. So weak wind is not the default explanation. Ruling it out does not make source water the winner, because other candidates remain.

| Study | Period | Finding | How read |
|---|---|---|---|
| Sydeman et al. 2014, *Science* 345, 77 | Up to 60 yr | Intensified in California; depends on period, season, latitude, data type | Via Bograd et al. 2023 |
| Pardo et al. 2011 | 1970-2009 | No discernible trend | Via Bograd et al. 2023 |
| Varela et al. 2015 | 1982-2010 | Increase in north, decrease in south | Via Bograd et al. 2023 |
| Quilfen et al. 2021, *Remote Sens. Environ.* 261, 112486 | 1996-2018 | Increase in the core, locally over 25% in seasonal transport; far south conflicts | Abstract |

**Exceptions:** the south may have weakened. Single events differ: NASA ties the 2014 coastal SST anomalies to weak winds. NOAA's BEUTI nutrient index fell significantly at 41-47N in 2018-2023, a short window and not a wind measure. Both from search summaries.

**Citation for the premise.** Garcia-Reyes et al. 2023, *Front. Mar. Sci.* 10. Read in full 2026-11-03. Likely origin from the user's recollection and timing, not proven (0 archive hits). MUR SST 2002-2022, no subsurface data. California "does not qualify as a thermal refugia year-round". Contraction by season (Table 3): fall in all three subregions, summer in central and equatorward, none in winter or spring. Annually, only the equatorward subregion contracted, and significance depends on the test: GLM p = 0.009, GLS p = 0.103 (Table 2). The authors say summer and fall trends are "likely due to" variability tied to "the strong MHW and El Niño events", with PDO also possible, so don't present this as chronic failure. They also name offshore warming "pressing on EBUS coastal footprints" and "advection from the south" in equatorward California.

**Evidence against "anymore".** Varela et al. 2018: 92% of coastal upwelling regions show mitigated warming at the coast relative to offshore. Seabra et al. 2019: similar for the California coast. Both via Bograd et al. 2023. The signal looks seasonally weaker, not gone. Say "weakened in summer and fall", not "no longer".

**Candidates for the weaker anomaly:**
- **Warmer source water:** our hypothesis. Argo measures it.
- **Stratification:** Di Lorenzo et al. 2005 (southern California, CalCOFI 1949-2000 plus model; abstract read). Stratification and a deeper thermocline cut upwelling efficiency within 50-100 km of the coast, offsetting stronger winds. Argo measures N2, but coverage that close to the coast is limited (check 6).
- **Surface heat flux:** same paper. Fluxes turn a wind-driven -0.5 C SST trend into net warming of about 1 C.
- **2014-16 heatwave and PDO:** from Garcia-Reyes et al. 2023.
- **Offshore warming and advection from the south:** from Garcia-Reyes et al. 2023.

**Links:**
- [Bograd et al. 2023, *Annu. Rev. Mar. Sci.* 15, 303](https://repository.library.noaa.gov/view/noaa/52661), trend passages read directly
- [Sydeman et al. 2014](https://experts.arizona.edu/en/publications/climate-change-and-wind-intensification-in-coastal-upwelling-ecos/)
- [Quilfen et al. 2021](https://archimer.ifremer.fr/doc/00694/80590/)
- [Garcia-Reyes et al. 2023](https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2023.1158472/full)
- [Di Lorenzo et al. 2005](https://ccelter.ucsd.edu/wp-content/uploads/bibliodocs/0007ccelter.pdf)
- [NASA, 2014 California coast warming](https://podaac.jpl.nasa.gov/OceanEvents/2014_09_04_CaliforniaCoast_warming)
- [NOAA CUTI/BEUTI indicators](https://ecowatch.noaa.gov/thematic/upwelling)

---

## Motivating literature

Literature check, 2026-11-03. Question: which papers motivated this story?

**Answer:** the record can't prove it. No paper in the archive states the stealth warming hypothesis, and the archive shows which papers got cited, not which sparked the idea. Garcia-Reyes et al. 2023 is the likely origin, from the user's recollection and timing.

| Paper | Tie to project | Finding | How read |
|---|---|---|---|
| Garcia-Reyes et al. 2023, *Front. Mar. Sci.* 10 | Likely origin, see "Wind and the cold anomaly" | California's cool SST footprint contracted seasonally, attributed mainly to events. SST only | Full text |
| Meinvielle & Johnson 2013, *JGR Oceans* 118, 6687-6703 | Storyboard | Undercurrent spiciness up and oxygen down on density surfaces, 1980-2012, 25-50N, on the slope. Water-mass change, no separate heat trend. Trends "likely reflect multidecadal ocean variability, at least in part" | Full text, math lost in paste |
| Zaba et al. 2020, *JPO* 50 | Likely match for storyboard's "Zaba et al. (2021)" | Poleward undercurrent heat advection warmed the 100-210 m layer, Sept 2015 | Abstract |
| Jacox et al. 2015, *JGR Oceans* 120 | Citation file from 2025-12-15 | El Nino brings weak upwelling and shallow, warm, fresh source water. Model, 1980-2010, 35-43N | Abstract |
| Bustos et al. 2024, *Front. Mar. Sci.* 11 | User was reading it; prompted the 130W bound change | More upwelling-favorable winds in most systems and nearshore SST drops, 2007-2019 vs 1993-2006. SST changes cover selected cold-event days, spring and summer only | Full text |
| Xiu et al. 2018, *Sci. Rep.* 8, 2866 | Rival route for Source warming | Model projection, about nutrients, not heat. Surface warming pushes isopycnals down, more in the gyre than near the coast | Full text |

**What this means for the story:**
- **Most evidence is event-scale.** Zaba and Jacox cover El Nino response, not a 20-year trend. Only Meinvielle gives a multi-decadal trend, and it may be variability.
- **Bustos cuts against the premise.** It reports stronger winds and nearshore cooling. It and Garcia-Reyes both show California spring cooling. They split in summer and fall, since Bustos keeps only cold-event days and has no fall.
- **Fixed-depth warming has an ordinary explanation.** Claude's reading of Xiu: if isopycnals deepen, a fixed 150-400 m layer warms with no new water mass. Warming that vanishes on density surfaces points to heave. Warming that stays points to water-mass change, as in Meinvielle. Both can coexist (check 4). Xiu's strongest deepening sits over 1000 km off Oregon, roughly 136W or beyond by Claude's estimate, and `californiav3` stops at 135W.
- **Heave sign varies.** Meinvielle finds isopycnals shoaling up to 1 m/yr near the coast at 30-35N, while denser ones deepen around 0.2 m/yr. Shoaling cools a fixed depth, so it could hide spiciness warming.
- **Our layers may miss the source depth.** Meinvielle says upwelled water comes from about 100-200 m. Skin stops at 100 m and Source starts at 150 m.
- **The upwelling band is narrower than our bins.** Garcia-Reyes puts it near 30 km. Our 0.5 deg bins are 45-55 km (check 6).
- **We have no warming-trend result of our own yet.** `vertical_delta_analysis.py` covers 2015 fit diagnostics only.

**Lines useful for a talk, from Garcia-Reyes et al. 2023:**
- Stronger winds are "not reflected in an expansion of cool SST footprints".
- Warming may become significant from "increased ocean temperature at depth, and increased stratification that limits the efficacy of upwelling". This is the closest sentence to our hypothesis, but it is one forward-looking clause, cited to Bakun et al. 2015 and Li et al. 2020.
- The authors recommend "in situ data when available". That is the opening for Argo.

**Citation fixes needed in the storyboard:**
- "Zaba et al. (2021)": search found no 2021 paper. 2020 is the best match, not confirmed.
- Meinvielle is cited for the 500-1000 m Background layer, but it covers the undercurrent to about 500 m.

**Leads, titles only:** Bakun et al. 2015; Li et al. 2020 (stratification); Jacox & Edwards 2011 (stratification and shelf slope); Barcelo et al. 2018 (pelagic refugia).

**Links:**
- [Meinvielle & Johnson 2013](https://doi.org/10.1002/2013JC009299)
- [Zaba et al. 2020](https://repository.library.noaa.gov/view/noaa/32960)
- [Bustos et al. 2024](https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2024.1446766/full)
- [Xiu et al. 2018](https://doi.org/10.1038/s41598-018-21247-7)
- [Garcia-Reyes et al. footprint code](https://github.com/farallon-institute/Garcia-Reyes_etal_2023_EBUSFootprint)

---

## Check before presenting

Ordered by Q&A risk. The story above is unchanged by these. Science decisions belong with the user and Antigravity.

1. **"Faster than expected" has no defined expectation yet.** The 700 yr applies to a 2500 m box. The paper never mentions a thermocline (0 text hits), so the 150-400 m layer has no timescale in this model. Back of envelope, same model: 1 K of surface anomaly warms the 2500 m box by 0.022 K/decade. The same heat into a 250 m layer gives 0.22 K/decade. A 10x gap comes from layer thickness alone, so a fast Source trend does not yet beat this null. The talk needs a stated number for "expected".
2. **The upwelling link is our inference, not Jeevanjee's.** The paper has 0 text hits for upwelling and SST. Attribute the timescales to the paper and the inference to us. Jeevanjee also has 0 hits in the exported Gemini chats, `~/.gemini/tmp/`, and `~/snap/antigravity-cli/`, so the timescale part of the story came from outside those.
3. **The SST premise has a trail and a likely citation, origin not proven.** Meaning confirmed by the user 2026-11-02: the cold anomaly weakened. It traces to `AE_LLM_Research/Gemini-Ocean Refugia Project Continuation.txt:1602`, where the user reports papers and articles attributing "less cold water at the surface" to weaker winds and less upwelling. No paper is named there or in the other chats and logs searched. Those papers favored wind, not warm source water. Warmer source water is our hypothesis, not a finding. The chat's reply (lines 1614-1650) frames it as pump failure (less wind) vs reservoir failure (warmer source water), plus "masking", where stronger wind and warmer source water cancel and SST looks like weak upwelling. That is Gemini's uncited reasoning, not a source. See also `argo_gemini_actions/2026-09-16_diebold_mariano_and_stealth_warming_mld_review.md` sections 2.1-2.2 for refugia failure and the stratification pathway. Garcia-Reyes et al. 2023 is now read in full, but it does not test warm source water: it has no subsurface data, and its authors point mainly to events. Cite it with that attribution and the GLS caveat. Evidence is under "Wind and the cold anomaly" above.
4. **Source warming faster than Background may not discriminate.** Any top-down warming fades with depth, so this result is also expected without any undercurrent heat. The Gemini chat (`Continuation.txt:1661`) claims this control shows the warming is "regional and structural". Global warming is also stronger in the upper ocean, so that claim does not hold by itself. Possible sharper checks: same layer coast vs offshore (chat lines 682-684), Source vs Skin trend, or the isopycnal heave vs spiciness split (Desbruyeres et al. 2017, already in `References/READING_LIST.md`).
5. **"Because of the shelf" may be challenged.** McCreary et al. 1987 ran models with and without a shelf. The abstract says solutions forced by a steady, equatorward, curl-free wind "all have" a coastal jet and a poleward undercurrent, which suggests a shelf is not required. It gives no per-model breakdown, so read the paper. Until then, section 3 says "tied to", not "caused by".
6. **Argo may not resolve the undercurrent core.** One source places the core off northern Baja within 20 km of the slope, at 150-600 m (Perez-Brunius et al. 2006, seen through a search summary only). Project bins are 0.5 deg, about 45-55 km, with 20-37 floats per 45-day window. The Source layer may blend undercurrent water with offshore water. The project's own bibliography agrees (`AE_LLM_Research/Annotated Bibliography  Argo Float Data and Subsurface Ocean Heat Content.md:123-129`): standard Argo suits boundary currents poorly, the shelf excludes floats, and glider lines fill that gap. Avoid claiming we observe the undercurrent directly.
7. **Sverdrup alone does not give the boundary asymmetry.** It describes the interior. The western boundary layer needs friction (Stommel, Munk), which is where the no-slip wall comes in. Also, McCreary et al. 1987 report that positive wind curl gives a poleward surface flow near the coast, so the nearshore Sverdrup sign is not simply equatorward.
8. **Other wording changes made in the story above, besides "tied to" in item 5.** (a) "Wind deflected alongshore" is fine if it means atmospheric flow around the North Pacific High, but it could be heard as the current being deflected. Section 2 instead says Coriolis turns the Ekman transport. (b) "Offshore pressure gradient" is right for the direction of grad p. Section 2 adds that the force points onshore.
9. **Seasonal timing may undercut source water as the cause of the shrinking footprint.** Added 2026-11-03. Numbered last so other check numbers stay stable, but this is a high Q&A risk. Garcia-Reyes et al. 2023 say "seasonal changes occur after the peak of upwelling". Spring shows no significant contraction, and spring SST trends are negative, though most trends are not significant. Claude's inference: warmer source water should show when upwelling is strongest. That fits the project's "not yet surfaced" framing, but conflicts with section 4 listing source water as a candidate for the shrink. Equatorward California upwells year-round, so it may differ. Also, the footprint is a fixed SST threshold, not an upwelling index: it is largest in Feb-Apr, and the authors say the solar cycle dominates its timing. Science call for the user and Antigravity.

---

## Presentation feedback, 2026-11-03

From Paban Bhuyal and Albion Lawrence, relayed by the user. The relayed text does not say which reviewer made which point. These are suggestions to consider, not decisions.

### As relayed

> Coarsening the time analysis might be good to avoid noise. It would limit the number of data points, but it would likely help with better average estimates over time and space. Instead of 1-2 month windows, consider 6 month windows. Maybe even 1 year. Other sources of information, VIIRS by NASA for SST. Spice and density would be good because you expect somewhat constant temperature behavior along density lines. VIIRS should be better than OISST.

### Where each suggestion meets the project (Claude's notes, not the reviewer's)

**Coarser time windows, 6 months or 1 year.**
- Todo: [1576f9e], test requested by the user 2026-11-03, not started.
- Now: GPR fits use 45-day windows on 10-day bins.
- Related: in the californiav3 2015 fits, time scales sit at their bounds. Matern is at 45 d in 34/34 windows, Gibbs at 200 d in 32-34 of 34 (recentactions [d4a17f3]).
- Tradeoff: fewer data points, as the reviewer says. Also, 1-year windows average out the seasons, while this story's SST signal is seasonal ("weakened in summer and fall", above). 6-month windows would need a same-season comparison, or the seasonal cycle aliases into any trend.

**VIIRS for SST.**
- Now: no satellite SST in the pipeline. The todo "SST Cross-Validation" lists OISST or MUR and recommends starting with OISST. [5890881] also names OISST.
- "Better than OISST" is the reviewer's claim, not checked here.
- From memory, verify: VIIRS flies on joint NASA/NOAA satellites and its record starts around 2012, while OISST starts in 1981. So VIIRS may not cover a multi-decade comparison. It is an infrared sensor, so it has gaps under cloud, and California summer stratus may matter.

**Spice and density.**
- Now: the pipeline works on depth layers. Density is derived, not stored: `sigma0 = gsw.sigma0(SA, CT)`, and the old parquets hold no density (todo, tanh fit item).
- Agrees with check 4 above, which names the isopycnal heave vs spiciness split as a sharper test (Desbruyeres et al. 2017). [c7e41a9] already has an open decision on delivering spiciness and isopycnal depth from the same pull.
- Wording to settle: temperature is not strictly constant along a density surface. Changes there are compensated by salinity, and that spice change is the signal this split isolates.

**Seismic ocean thermometry (lead from the user, 2026-11-03).**
- Jorn Callies has temperature estimates in water from seismographs. Logged under [5890881] as a candidate source.
- From memory, verify: Wu, Zhan, Peng, Ni, Callies 2020, *Science*. Earthquake T-wave travel times give path-averaged, depth-weighted temperature change over long ranges. Coverage of the California Current not checked.
