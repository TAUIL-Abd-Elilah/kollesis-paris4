# kollesis-paris4

A CT-only detector for **kolleseis** (the glued overlaps where papyrus sheets were pasted into a roll) on PHerc. Paris 4, and a record of what did and did not work when we tried to grow it beyond the 7 joins the Vesuvius Challenge team marked on the Grand Prize banner. Every test had its pass bar written down before it ran. Failed tests are listed too.

**Status, 6 Dec 2026 (late):** five more registered tests failed (EYE1, TC1, TH1, TH3, FC1; see "Late 6 Dec: eye labels, texture, thickness, face-cue chain"). At the 7 GP joins the sheet is a little thicker than around them (+1 to +17 µm), but not doubled. No cue found so far separates joins from tears, or finds joins outside GP.

**Status, 6 Dec 2026 (evening):** the Paris 4 detector does **not** transfer to other scrolls. On 346 surfaces built around human-tagged fibre ends on PHerc 0139 and 1451, it scores tagged joins no higher than tagged breaks and plain ends (AUC .488). A model trained on one scroll's tags does not find the other scroll's (AUC .459 / .496). A hand-made cross-fibre discontinuity score does not separate them either (X4, AUC .558). See "Cross-scroll negative results (X2–X4)".

**Status, 6 Dec 2026:** unchanged below, plus a physical join cue and a cross-scroll check (see "6 Dec additions"). Joins outside the GP section are still not found.

**Status, 5 Dec 2026 (replaces the 4 Dec status)**
- **Shown:** trained on 6 of the 7 marked GP joins, a small CNN finds the 7th, for each of the 7 choices of held-out join (leave-one-out). Held-out AUC mean .917, and the top-scoring column lies within 16 mm of the banner arrow on 7 of 7 flats (chance about 4e-5). Judged against the raw banner arrows (no corrections). See "Main result".
- **Shown (O13, registered before it ran):** the same leave-one-out works on the public spiral segments themselves (the data a full-scroll map would use). The held-out join is found within 16 mm on 5 of 7 (binomial p .005; one fold sits at a segment edge with no score and counts as a miss). Mean AUC .939. Errors lean about −10 mm, a small systematic offset. `results/o13/o13_result.txt`.
- **Shown:** placed in 3D on the public spiral meshes, the 7 GP joins are 157–179 mm apart along the sheet (about 165 mm). The 3D tools here export any join as a full-height line in the VC3D `same_windings.json` format.
- **Not shown:** any join outside the GP section. Self-training outward along the spiral picks up **tears and radial cracks**, not joins (see "What went wrong"). The outer part of the scroll stays unsolved after 8 tries (O3, O6–O12).
- **Withdrawn:** the 4 Dec claims O2 and O4 (chain labels from ring 1–4 give held-out AUC .802 / .876). They depended on our own corrections to the arrow positions (worth about +.10 AUC) and on labels locked to one angle of the roll. With raw arrows and the per-turn structure removed, the same chain gives .48–.67 (O10, fail).
- **Not done:** no new join has been checked by a human.

## Main result (leak-free leave-one-out on the GP section, raw arrows)
Model `b_k` (O12 baseline): trained on the GP flats except flat k, plus the 6 other joins mapped onto the spiral segments in 3D. Patches within 25 mm of flat k's join on the spiral are left out of training.

| Held-out flat | 0929 | 1005 | 1007 | 1210 | 1012 | 1022 | 0702 |
|---|---|---|---|---|---|---|---|
| AUC (join ±8 mm vs > 25 mm) | .956 | .668 | 1.0 | 1.0 | 1.0 | .792 | 1.0 |
| Peak column − arrow (mm) | −15.1 | −12.3 | −8.8 | +1.2 | −2.0 | +14.9 | −12.5 |

- 7 of 7 peaks lie within 16 mm of the arrow. The chance of that per flat is min(1, 32 mm / flat width): .21, .17, .14, .52, .22, .13, .59. All 7 together: about 4e-5.
- **Limits:**
  - This is a descriptive test, not a gate registered in advance.
  - Only 7 joins exist, all in one 1.3 m section of one scroll.
  - The banner arrows are placed by eye on a low-resolution image, to about ±5–10 mm.

## What went wrong outside GP (found 4–5 Dec)
1. **Per-turn repeat.** Outside GP the column score of every model repeats once per turn of the roll, including a model trained on random labels. The best autocorrelation lag is 135, 120, 95 and 75 mm, where one turn is 141, 120, 100 and 76 mm.
2. **Labels sit on tears.** Pseudo-labels picked from top scores cluster in angle (Rayleigh p down to 1e-16). The montages show why:
   - `results/o9_mont.jpg`: row 1 shows the 7 GP joins; rows 2–3 show outer labels.
   - The outer labels sit on the same full-height tear edge, seen again on each turn, and on edges of missing sheet.
   - Labels there have 17–23 % missing pixels within ±15 mm. The GP joins have 3–9 %.
3. **The test cannot tell joins from tears.**
   - Labels on tears pass the leak-free GP test: O9 .822, O11 .866.
   - Labels with the per-turn structure removed fail it: O10 .48–.67.
   - So that test measures "straight vertical edge". A join is one, and so is a tear.
4. **Spacing tells them apart.** In the outer turns (one turn ≈ 145–150 mm), joins about 165 mm apart should drift by about 36° per turn. The tear labels step one turn (≈ 149 mm) and drift about 3.5° per turn.
5. **Training against tears did not fix it.** Adding the tear positions as negatives (O12 `t_k`) kept the GP result (.860). But the new outer labels moved to another set of angles (p = .002), so it failed its own rule.

## All outer tests (reported as run)

| Test | What changed | Held-out GP AUC (bar .766) | Labels angle-locked? | Verdict |
|---|---|---|---|---|
| O3 | chain rings 5–7 | .527 / .655 / .743 | – | fail |
| O6 | round-2 self-training | .39 / .716 | – | fail |
| O7 | ring 5 from the two nearest rings | .696 | – | fail |
| O8 | 750 mm steps, consensus labels | .538 / .753 / .687 | – | fail |
| O9 | leak-free outer chain, all peaks | .822 | yes, p 9e-17 (tears) | passes the AUC bar, labels are tears |
| O10 | per-turn structure removed, raw arrows, all 7 rings | .526 / .502 / .669 / .635 / .526 / .552 / .477 | mostly no | fail |
| O11 | O9 minus peaks near missing sheet | .866 | yes, p 8e-10 (beside the same tears) | passes the AUC bar, labels are tears |
| O12 | GP joins + tear negatives | .860 | yes, p .002 | fail (registered rule) |

- **D1** split O10's two changes on ring 5.95–7.45 m:
  - old labels with raw arrows: .773;
  - per-turn structure removed, with corrected arrows: .720.
- **Earlier failures:**
  - Periodicity tests (K2-P4, O1): p = .66 and .61. They have low power.
  - Thickness in [kollesis-0139](https://github.com/TAUIL-Abd-Elilah/kollesis-0139): AUC .538.
  - Glue-band and fibre-continuity scores: 2–5 of 7 joins, all below their bars.
  - Mesh geometry: the gap to the neighbouring windings does not widen at the joins, AUC .47–.56.

## 6 Dec additions: a physical join cue, a cross-scroll check, and more nulls
Every test below had its pass bar written down before it ran. Scripts are in `code/extra/` (research scripts with local paths).

**A physical cue that separates joins from tears (exploratory, `face.py`).** At a join, one face of the sheet is brighter across the depth slabs, as an extra glued layer would be.
- F0 = mean(depth slabs 0–2) − mean(slabs 3–5), on the spiral segments, 5 mm bins.
- At the 7 GP joins: above the GP background at all 7, AUC .751. The other face gives .478.
- At the 190 outer pseudo-labels that turned out to be tears: AUC .518 (no cue).
- At 4× resolution (L3, 19 µm; P16) the cue is the same: AUC .756, above background at 7/7. Bar .85 not met, so resolution is not the limit.

**Cross-scroll check on human-tagged joins (X1, `x1an.py`).**
- Annotators tagged kollesis ends (`kollesis_termination`) on PHerc 0139 fibres. 4 of these lie on published 0139 segment surface volumes.
- A model trained on all 7 Paris 4 GP joins (frozen) scored those segments.
- Local peak percentile in the segment: the 4 tagged joins .96 .97 .48 .96; 46 tagged breaks / untagged ends median .88.
- AUC .747, one-sided Mann-Whitney p .054. The bar (AUC ≥ .80, p < .05) is not met; n = 4. Suggestive only.

**Failed tests (registered):**

| Test | What | Result |
|---|---|---|
| O14 | follow the ~165 mm join spacing outward from GP, chain windows vs half-shifted controls | Wilcoxon p .32, n 22: fail |
| O15 | face-blind CNN (slabs 0–2, 6–8 hidden); do its middle-scroll peaks carry F0? | MWU p .33: fail (GP LOO still .857) |
| P16 | F0 at 19 µm | AUC .756 < .85: fail |
| X1 | Paris 4 GP model at 0139 tagged joins | AUC .747, p .054: not shown |

**Exploratory nulls at the 7 GP joins (known-answer checks):**
- Ends of long surface-prediction tracks (team spiral dataset `tracks/`): AUC .42–.46.
- lasagna gradient magnitude (winding density): AUC .548.
- Horizontal CT crops judged blind by eye: 4 of 12 correct (chance).

**Label sources checked:**
- Team `same_windings.json`: 154 lines, none marked as joins.
- Public `eval_fibers` (645 traces): all tag lists empty.
- 0332 and 1451 tagged joins: they do not lie on published segment meshes (different frame, or debug patches).

## Cross-scroll negative results (X2–X4; 6 Dec evening)
Both bars were written down before anything was scored; each test ran once. Scripts are in `code/extra/`; results in `results/x2x3/`.

**Data.** Annotators tagged fibre ends on PHerc 0139 and 1451 as `kollesis_termination` (a join), `break`, or plain end. These tags sit on the fibre traces, not on any published segment surface, so we built our own surfaces:
- Items: horizontal fibres that run at least 5 mm on both sides of the tag. 0139: 53 joins, 120 breaks/ends; 1451: 53 joins, 120 breaks/ends (346 surfaces, 0 failures).
- Surface (`surf2.py`, `x2one.py`, `x2batch.py`): the middle row is the annotated fibre itself (±15 mm along it, following its own z). It is tracked ±2 mm up and down by snapping to the sheet ridge, then rendered as 9 depth slabs (±125 µm) at 76.8 µm/px, like the Paris 4 inputs. Air (centre slab < 70) is masked.
- 0139 is crumpled: the full 10 mm height used on Paris 4 could not be tracked there (the tracker switches sheets), so the surfaces are ±2 mm.

| Test | What | Result | Bar | Verdict |
|---|---|---|---|---|
| X2 | frozen Paris 4 model (all 7 GP joins, 5 seeds) on the tile centred on each tag | pooled AUC .488, p .64 (106 joins vs 240 breaks/ends) | AUC ≥ .70, p < .01 | fail |
| X3 | train on one scroll's tags, test on the other (same net, 5 seeds) | 0139→1451 .459, 1451→0139 .496, combined p .75 | both ≥ .65, p < .01 | fail |
| X4 | no learning: do the *other* fibres above and below the tag change at the tag column? (left/right profile correlation, `x4.py`), joins vs plain ends | pooled AUC .558, p .063 (0139 .605, 1451 .520) | ≥ .65, p < .01, both scrolls > .5 | fail |

- X2 per scroll: 0139 .399 (joins score *lower*), 1451 .582 (p .043, uncorrected). Joins vs breaks .537, vs plain ends .439. The face cue (F0) at the tag: .514.
- Papyrus share near the tag separates joins from **breaks** (AUC .69–.83) but not from **plain ends** (.45–.54). Breaks sit at damage, so this is not a join cue.
- **Confound:** the share of papyrus (non-air) pixels in the tile alone gives .640 on 0139 (p .002) and .61 / .60 in X3. So on 0139, joins sit where the sheet tracks better. The surfaces differ a little in geometry between classes, and no CT pattern beyond that was found.
- **Reading:** with X1 (AUC .747, n = 4, not significant) the GP detector is specific to Paris 4. In ±2 mm surfaces, tagged joins on 0139 and 1451 show no shared CT signature that a small CNN can learn. This does not show a join is invisible in CT. The surfaces are short (4 mm tall), and the tags are annotators' opinions.
- `results/x2x3/x2_items.csv` lists every item: scroll, kind, fibre trace file, tag position (L0 voxels), tag logit, tile valid fraction, F0.

## Late 6 Dec: eye labels, texture, thickness, face-cue chain (EYE1, TC1, TH1, TH3, FC1)
Each bar was written down before the test ran; each test ran once. Scripts are in `code/extra/`; results are in `results/dec6late/`.

| Test | What | Result | Bar | Verdict |
|---|---|---|---|---|
| EYE1 | Claude's eye on 15 blind 60 × 50 mm windows of the GP flats (7 with a join, 8 without), 76.8 µm/px, centre slab and face difference, random flips | 2 of 7 joins found within 10 mm (p .74); a join marked in 5 of the 8 windows that have none | ≥ 5 of 7, p < .05, false alarms ≤ 1/3 | fail |
| TC1 | no learning: do texture and depth statistics change across a join (two different sheets) but not across a tear (one sheet)? 10 descriptors, 45 mm windows left and right of each column, on the spiral segments | GP joins AUC .674; tears AUC .691 | joins ≥ .80, tears ≤ .60 | fail: tears change as much as joins |
| TH1 | thickness of the bright sheet run along depth at 2.4 µm steps (L3 surface volumes of the 3 GP spiral segments) | GP-join AUC .648; at the 7 joins the sheet is +13, +1, +16, +17, +3, +9, +12 µm thicker than the 57 µm median | AUC ≥ .80 | fail: thicker, not doubled |
| TH3 | the same thickness at 4.8 µm, just inside vs just beyond human-tagged fibre ends on 0139 and 1451 (local crops), joins vs plain ends | pooled AUC .550, p .051 (0139 .613, 1451 .493); no doubling in any class | ≥ .65, p < .01, both scrolls > .5 | fail |
| FC1 | the O14 chain (step outward one sheet width at a time from the outermost GP join and compare with half-shifted control windows), with the face cue F0 in place of the CNN score | chain z median 2.67 vs control 2.14, Wilcoxon p .147; chain angles Rayleigh p .97 | p < .05 and no angle lock | fail |

- **Eye labels:** at 76.8 µm the joins look like the many other straight lines and cracks in the flats. An earlier eye test on CT cross-sections was also at chance (4 of 12). So no join labels were made by eye.
- **Thickness:** all 7 GP joins are thicker than the background (5 of 7 by more than 1 sd), but by 1–17 µm, not by a second sheet. Either the overlap was pressed thin when it was glued, or these volumes do not resolve it. As a detector, thickness (.648) is weaker than the face cue F0 (.751).
- **TH3 by class (median thickness just inside / just beyond the tag, µm):** 0139 joins 86/72, plain ends 84/77, breaks 82/67; 1451 joins 82/77, plain ends 86/77, breaks 91/72. The sheet is thinner beyond every kind of end; joins do not stand out.
- **Team example:** the team's example join (L2 5478, 4807, 14145) lies outside GP (arc about 7.9–8.5 m). Its nearest spiral-mesh nodes on 7 windings are all 0.2–0.3 mm away, so its winding is ambiguous. FC1 put no chain position near it.
- **FC1 on dev:** run inward through GP, the same chain lands within 16 mm of the next join on 5 of 6 steps. That is the data I had looked at, and chance for that is about .30, so it is not evidence.

## Method
1. **Input:** 9 depth slabs from the public 2.4 µm surface volumes, averaged to 76.8 µm/px.
2. **Patches:** 30 × 10 mm (392 × 130 px). Only patches with at least 98 % valid pixels are used. Every patch is normalised (mean and sd removed).
3. **Model:** a small CNN (4 strided blocks, 24–48 channels). 5 seeds, 600 steps each.
4. **Labels:** positives within 8 mm of a join; negatives beyond 25 mm.
5. **Arc frame:**
   - The 28 spiral segments (`20260701*-wAAA-BBB`) are laid end to end. Arc 0 is the outer end; GP is arc 10251–11561 mm.
   - Angle comes from the public umbilicus.
   - The 3D check (`radial.py`) agrees with this frame: the neighbouring winding lies at ±1 turn, within ±2 mm for 90 % of points.
6. **3D placement of the GP joins (`gp3d.py`):**
   - banner arrow → column on the GP flat's 2.4 µm mesh;
   - → nearest node on the spiral meshes;
   - → arc. Results are in `results/3d/gp_arc.json`.

## Files
- `code/kollesis.py`: label / placebo / train / score / gpauc modes. Set `KOL_DATA` to the data folder. Options:
  - `RAW=1`: banner arrows without offsets.
  - `EXCL=<seg>`: drop one GP flat.
  - `NOGP=1`: no GP data.
  - `ANGLE=1 NB=-3,-2,-1,1,2,3`: subtract the same-angle score on nearby turns.
  - `RELAX=1`: no top/bottom-half filter.
  - `VOID=0.10 VW=15`: drop peaks near missing sheet.
  - `NEGL=<labels.json,...>`: positions used as hard negatives.
  - `IGN=<arc,...>`: ignore ±25 mm around these arcs.
- `code/acf.py`: score autocorrelation vs one turn.
- `code/radial.py`: 3D radial neighbours (the windings directly outside and inside each point).
- `code/gp3d.py`: GP arrows → 3D → spiral arc.
- `code/export3d.py`: joins → `same_windings.json`.
- `code/prep_meshes.py`: downloads the meshes the 3D tools need.
- `code/prep_spiral.py`, `prep_gp_flats.py`, `prep_arc.py`: download and prepare the CT data with range reads.
  - Data source: `s3://vesuvius-challenge-open-data/PHercParis4`.
  - Umbilicus: `representations/umbilicus/20260411134726-umbilicus-20260524235033.json`.
- `results/3d/gp_joins_3d.json`: the 7 known GP joins as full-height 3D lines (L2 voxels), in the VC3D point-collection format.
- `results/o4`, `o9`–`o12`, `d1`: per-fold labels and AUC logs (`LOC` lines give the peak position on each held-out flat). `results/o9_mont.jpg`, `results/o11_mont.jpg`: label montages.
- `code/extra/eye1_build.py`, `tc1.py`, `th1.py` with `th1an.py`, `th3.py`, `fc1.py`: the late 6 Dec tests. `results/dec6late/`: their outputs, EYE1's answers (written and hashed before the key was opened) and its key.
- `labels/R1–R7.json`: the old ring pseudo-labels (angle-locked; kept for the record).

## Run
```
set KOL_DATA=data
python code/prep_spiral.py
python code/prep_arc.py umbilicus.json
python code/prep_gp_flats.py https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4/segments/SEG/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr 4 20230929220926 20231005123336 20231007101619 20231210121321 20231012184424 20231022170901 20230702185753
python code/prep_meshes.py
python code/gp3d.py                                  # -> data/gp_arc.json
rem leave-one-out on the GP section (one fold shown; GPS_k.json = the 6 other joins' arcs, see results/o12)
set RAW=1& set EXCL=20230929220926& set IGN=10353.0
python code/kollesis.py train b results/o12/GPS_20230929220926.json
python code/kollesis.py gpauc b
python code/export3d.py results/3d/gp_joins_arc.json joins_3d.json
```
Needs torch and a GPU for training. One train + GP check takes about 4 min on an RTX 3090. The 3D tools run on CPU (radial.py needs about 6 GB RAM).

## Credits
- **Vesuvius Challenge team:** the scan, the segments and meshes, the umbilicus, the GP banner join marks, and the kollesis idea in the winding-annotation docs.
- **Diego-dcv** (vesuvius-topological-grid): sheet-width estimates for Paris 4.
- **villa** `fiber_uv_kollesis.py` and **VC3D** FiberMapKollesis: related seam tools.

Code: MIT. Data derived from Vesuvius Challenge open data: CC BY-NC 4.0.
Developed with AI assistance under my direction.
