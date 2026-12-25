# Plan: add Claude's critique + your check-list to Antigravity's 2026-10-08 report

## Context
Antigravity answered request [e5a2b8c] in
`ae_plans/agy_research_reports/2026-10-08_argo_mld_pycnocline_and_baroclinic_modes_rossby_radius_review.md`.
Its main recommendation holds: compute c1 from N²(z) with an eigen solve plus a WKB check, and drop H1/MLD/tanh.
Its code and several literature claims don't hold. You want the critique written into the report, with the literature items you must check yourself listed out.
Code fixes stay with me, for later. No code changes in this plan.

## Steps
1. Copy the report to the scratchpad first, so I can diff it afterward (it's untracked, so git won't show the change).
2. In the report header, after the `**Related Request:**` line, insert one line:
   `**Claude verification critique:** see §5 (appended 2026-10-08). NOT yet approved by the user.`
3. Append §5 (text below) to the end of the report. Antigravity's existing text is not changed.
4. Log the work in `argo_claude_actions/AE_claude_recentactions.md` as new entry [9d3f6a2] (verified report, critique appended).
5. In `argo_claude_actions/AE_claude_todo.md`:
   - Add new top item [7b1e4c8]: "USER: check report §5.1 items M1-M8."
   - Change the [e5a2b8c] status line to: "Antigravity answered; Claude verified [9d3f6a2]; waiting on [7b1e4c8] + decisions D1-D3."
6. Register the edits with `graph_register_edit` and add two memories.

I won't touch Antigravity's own todo/lessons files. IDs 9d3f6a2 and 7b1e4c8 are checked unique.

## Text appended as §5

```markdown
---

## 5. Claude Verification Critique (2026-10-08)

Added by Claude. Antigravity's text above is unchanged. **Not yet approved by the user.**

**Bottom line:** the main recommendation is sound: get c1 from N²(z) with an eigen solve plus a WKB check, and drop H1/MLD/tanh.
The §3 code has bugs, and several literature claims need checking.

### 5.1 For the user to check by hand (literature)

**M1. Flierl 1978: where the two-layer interface sits** (§1 verdict 1, §2.1 "Theoretical Basis")
- Claim: the interface sits where mode-1 velocity changes sign, "in the main thermocline (200–400 m)".
- Check: what Flierl 1978 actually says. [doi:10.1016/0377-0265(78)90002-7](https://doi.org/10.1016/0377-0265(78)90002-7)
- My evidence: in our 2015 profiles, the sign change sits at a **median 710 dbar**, not 200–400 m.
- The same claim is repeated in `AE_gemini_lessons.md` and `AE_gemini_todo.md`.

**M2. Houry et al. 1987: broken link** (§4, reference 3)
- The link URL says `(1998)` and **returns a 404**.
- The correct DOI resolves: [10.1175/1520-0485(1987)017<1619:BVFARR>2.0.CO;2](https://doi.org/10.1175/1520-0485(1987)017<1619:BVFARR>2.0.CO;2)
- Check: does the paper support the WKB check it's cited for?

**M3. Chelton 1998: WKB accuracy numbers** (§1 verdict 2, §2.2 item 3)
- Claim: WKB runs about 6.5% high on average; 68% of cases within ±9%, 95% within ±24%.
- I couldn't open the PDF (403), so these are **unverified**.
- Also check the California Current values (c1 2.0–2.5 m/s, R_d 25–30 km) against Chelton's maps or ceoas.oregonstate.edu/rossby_radius.
- My evidence: our c1 is about 2.0 m/s using only the top 2000 dbar. That fits.

**M4. Ji 2025 / Romero 2023: tanh + linear background** (§1 verdict 3, §2.3 remedy 1)
- Claim: these papers fit tanh **plus a linear βz term** to density, and that gives δ 5–15 dbar, z_p 30–50 dbar.
- Check: is the βz term in either paper, and do they fit temperature or density?
- Both papers exist, but both are **temperature** thermocline papers.
- The δ/z_p numbers are a guess; nobody has run this fit.

**M5. Chu & Fan: "split-and-merge"** (§1 verdict 3, §2.3 remedy 2)
- I believe split-and-merge is Thomson & Fine 2003, not Chu & Fan.
- Chu & Fan's papers are "optimal linear fitting" (2010) and "maximum angle" (2011).
- Also check the claim that their method is "immune to noise and inversions".

**M6. Gill 1982 §6.4** (§2.1)
- Check the section number, and that it says the two-layer interface is the thermocline.
- I did not check this.

**M7. Holte & Talley 2009 description** (§2.3 remedy 3), low priority
- Check the "five metrics + decision tree" summary.

**M8. "Stealth Warming confirmed"** (§1 verdict 4, §2.4)
- This is a science judgment, so it's your call.
- My view: an overclaim. It rests on one year of offshore floats, and the shelf is unsampled.
- Upwelling also brings Source water up, and that is the hypothesis's own mechanism.
- MLD exceeds 100 dbar in 11 profiles; the sharpest-stratification depth exceeds 150 dbar in 16.

### 5.2 Checked by Claude (code and numbers; Claude fixes these at implementation)

- **C1. Solver bug.** The §3 code builds the matrix wrongly when levels are unevenly spaced, as in Argo profiles.
  - Test case with a known answer: exact 2.55 m/s; on an Argo-like grid the code gives **1.91 (25% low)**.
  - The standard symmetric form gives the exact answer.
- **C2. Floats don't reach the bottom.** The code treats the float's deepest level as the seafloor.
  - Our 2015 floats stop at a median 1200 dbar; only about 25% reach 2000.
  - Test (float stops at 1200 m, water 4000 m deep): code gives 0.50 m/s against an exact 2.55. Biggest risk; see D1.
- **C3. Docs don't match the code.** It claims a fast tridiagonal solver; the code uses a slower general one. The "/1.065" fallback is ad hoc.
- **C4. Case B (§2.1).** H1 = 240 m was picked to give the right answer. It isn't derived.
- **C5. Numbers disagree across files.** The R_d underestimate is "up to 10×", "3–10×" and 16× (the report's own Case A). c1 is 0.17 vs 0.15.
- **C6. Confirmed.** The MLD seasonal numbers (13 dbar Jul → 62 dbar Dec) and the tanh-failure explanation both match our results.
- **C7. Extra support for dropping tanh.** A tanh fit's c1 comes out at only 0.9 m/s, because it sees just the top 300 dbar.
- **C8. DOIs.** Flierl, Chu & Fan, Lorbacher and Ji all resolve correctly. Houry: see M2.

### 5.3 Decisions still open (user)

- **D1. Water below the float's deepest level.** Options:
  - (a) Compute c1 over 0–1000 dbar for every profile; the bias is roughly uniform, so the kernel multiplier absorbs it.
  - (b) Fill in below each float from the WOA23 climatology down to the GEBCO seafloor.
  - (c) Use only floats that reach 2000 dbar.
- **D2. Tanh fit.** Drop it, or test tanh + linear as an MLD diagnostic only.
- **D3. Feedback to Antigravity.** A follow-up request file, or you relay it.
```

## Verification
- `diff` the scratchpad copy against the edited report: only the 1 header line and §5 should differ.
- The report has exactly one `## 5.` heading and items M1–M8.
- The log entries [9d3f6a2] and [7b1e4c8] appear at the top of the Claude recentactions and todo files.
