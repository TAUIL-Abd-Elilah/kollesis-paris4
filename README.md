# kollesis-paris4

A CT-only detector for **kolleseis** (the glued overlaps where papyrus sheets were pasted into a roll) on PHerc. Paris 4. It starts from the 7 joins the Vesuvius Challenge team marked on the Grand Prize banner, then trains outward along the spiral on its own pseudo-labels. Every step was checked with a test written down before it ran. Failed tests are listed below too.

**Status, 4 Dec 2026 (corrected the same day)**
- **Shown:** a detector trained only on pseudo-labels from arc 4.45–10.25 m finds the joins on held-out GP flats (O2, O4, O5 below).
- **Not shown:** that the pseudo-labels outside GP are joins. They are partly angle-locked (see "Angle problem"). An earlier version of this page said the detector "works" from 4.45 m to 11.56 m; that was too strong.
- **Not shown:** the outer 4.45 m failed in every try (O3, O6, O7, O8). Regular join spacing was never shown beyond the GP section.
- **Not done:** no new joins have been checked by a human.

## Angle problem (found 4 Dec)
- Outside GP, the column score of every model repeats once per turn of the roll. This includes a model trained on random labels. The best autocorrelation lag is 135, 120, 95 and 75 mm where one turn is 141, 120, 100 and 76 mm. Joins should repeat at the sheet width (about 15–17 cm) instead.
- The ring labels cluster in angle: ring 3 Rayleigh p = .005, with 6 of 10 labels at 70–85°.
- Likely causes are radial cracks or folds through many windings, or appearance that changes with angle.
- Subtracting the score at the same angle on the two turns either side removes the per-turn repeat. A re-run of the whole chain with that correction (O10) is running.

## Main results (all leak-free: the tested GP flat is never seen, directly or through its labels)

| Test | What it measures | Result | Bar (fixed in advance) | Verdict |
|---|---|---|---|---|
| O2 | LOSO chain, ring 1 labels → held-out GP flat AUC | mean .802 | ≥ .70 and above all 23 random-label models (max .766) | PASS (p = 1/24) |
| O4 | Same chain out to ring 3 (5.95–7.45 m) | mean .876 | same | PASS |
| O4 | Same chain out to ring 4 (4.45–5.95 m) | mean .781 | same | PASS (marginal) |
| O5 | Model trained only on rings 1–4 labels (no GP) → join position on the held-out flat | 5/7 within 16 mm (all 5 within 8 mm); AUC mean .933 | ≥ 4/7 and binomial p < .05 | PASS (p = .014) |

Held-out errors in O5 (mm): 0929 −21.0, 1005 −3.0, 1007 −7.7, 1210 −3.8, 1012 −7.1, 1022 +102.0, 0702 +0.6. On flat 1022, every model peaks about 10 cm from the mark. That could be a second glue line or a wrong reference. It is not claimed either way.

## Tests that failed (reported as run, not re-tuned)
- **Periodicity (K2-P4, O1):** no excess of peak pairs at the sheet width (~16–17 cm) outside GP. p = .66 and .61. A power check run afterwards shows this test is weak. It passes only 5 % of the time when half the peaks are real joins.
- **Outer rings:**
  - O3, ring 5 (2.95–4.45 m) .527, ring 6 .655, ring 7 .743.
  - O6 round-2 self-training: ring 5 .39, ring 6 .716.
  - O7, ring 5 from the two nearest rings only: .696 (bar .70). Closest try, still a fail.
  - O8, 750 mm steps from consensus labels: .538 (2.95–4.45 m), .753 (1.45–2.95 m), .687 (0–1.45 m).
- **Earlier hand-made features:**
  - Thickness: [kollesis-0139](https://github.com/TAUIL-Abd-Elilah/kollesis-0139), AUC .538.
  - Glue-band and fibre-continuity scores on the GP section: 2–5 of 7 joins found, all below their bars.

## Controls
- **Random labels:** 23 models trained on random positions in the same rings. Their mean GP AUCs run from .254 to .766.
- **Intactness:** labels picked by surface intactness give AUC .19, and raw column intactness gives .473. So the detector is not just finding intact sheet.
- **Brightness:** every patch is normalised (mean and sd removed), so absolute brightness is not used.

## Method
1. **Input:** for each surface, 9 depth slabs from the public 2.4 µm surface volumes, averaged to 76.8 µm/px.
2. **Patches:** 30 × 10 mm (392 × 130 px). Only patches with at least 98 % valid pixels are used.
3. **Model:** a small CNN (4 strided blocks, 24–48 channels). 5 seeds, 600 steps each.
4. **Labels:** positives are patches whose centre is within 8 mm of a join. Negatives are more than 25 mm from any join.
5. **Arc frame:** the 28 spiral segments (`20260701*-wAAA-BBB`) are laid end to end. Arc length comes from their normalized meshes, angle from the public umbilicus. Arc 0 is the outer end; the GP section is arc 10251–11561 mm.
6. **Pseudo-labels per ring (1.3–1.5 m of arc):**
   - Score each column (median over rows).
   - Keep peaks at least 30 mm apart.
   - Keep only peaks where the top half and the bottom half both score in the ring's top quarter.
   - Take round(length/150) peaks.

## Ground truth and its limits
- **Joins:** the 7 red arrows on the team's GP banner image ("GP-banner-kollesis-textures-lowres", posted on the Vesuvius Discord, 29 Aug 2024). Each arrow is placed on its flattened GP segment as a fraction of the segment width (`A` in `code/kollesis.py`).
- **Refinement:** each arrow is moved by an offset of −17 to +15 mm. The offsets come from our earlier glue-band score, which used the public ink models (G4 in the notes).
- **Small sample:** only 7 joins. Nothing outside GP has a human label.

## Files
- `code/kollesis.py`: the label / placebo / train / score / gpauc / test modes. Set the `KOL_DATA` environment variable to the data folder.
- `code/prep_spiral.py`, `code/prep_gp_flats.py`, `code/prep_arc.py`: download and prepare the data with range reads only.
  - Data source: `s3://vesuvius-challenge-open-data/PHercParis4`.
  - Umbilicus: `representations/umbilicus/20260411134726-umbilicus-20260524235033.json`, scale 0.25.
- `code/joinmap.py`: candidate join map along the arc, from any score folder.
- `code/acf.py`: the angle check (score autocorrelation vs one turn of the roll).
- `labels/R1–R7.json`: ring pseudo-labels (arc mm).
- `results/o4/`: per-fold chain labels and AUC logs, including the O5 `LOC` lines.
- `results/map/`: the join-score profile for arc 4.45–11.56 m (`map_s_r4.png`, `.json`).
  - It comes from the model trained on GP plus rings 1–4, so inside GP it is not a test.

## Run
```
set KOL_DATA=data
python code/prep_spiral.py                                      # 28 spiral segments -> data/k2 (~3 GB)
python code/prep_arc.py umbilicus.json                          # arc frame -> data/k2m
python code/prep_gp_flats.py https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4/segments/SEG/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr 4 20230929220926 20231005123336 20231007101619 20231210121321 20231012184424 20231022170901 20230702185753
python code/kollesis.py train m labels/R1.json,labels/R2.json   # GP flats + ring labels; NOGP=1 drops GP, EXCL=<seg> drops one flat
python code/kollesis.py score m s_m
python code/kollesis.py gpauc m
python code/joinmap.py s_m 4450 11561 map.json
```
Needs torch and a GPU for training. One train + GP check takes about 4 min on an RTX 3090.

## Credits
- **Vesuvius Challenge team:** the scan, the segments, the umbilicus, the GP banner join marks, and the kollesis idea in the winding-annotation docs.
- **Diego-dcv** (vesuvius-topological-grid): sheet-width estimates for Paris 4.
- **villa** `fiber_uv_kollesis.py` and **VC3D** FiberMapKollesis: related seam tools.

Code: MIT. Data derived from Vesuvius Challenge open data: CC BY-NC 4.0.
Developed with AI assistance under my direction.
