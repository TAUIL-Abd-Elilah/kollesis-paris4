# kollesis-paris4

A CT-only detector for **kolleseis** (the glued overlaps where papyrus sheets were pasted into a roll) on PHerc. Paris 4, and a record of what did and did not work when we tried to grow it beyond the 7 joins the Vesuvius Challenge team marked on the Grand Prize banner. Every test had its pass bar written down before it ran. Failed tests are listed too.

**Status, 10 Dec 2026 (final for December):** a frozen self-supervised CT model does not find joins either (D1). We embedded 128³ crops (9.6 µm) around 964 human tags made on 0139 and 1451 after 24 Sep, with the team's DINOVOL teacher `scrollprize/dinovol_ps8_9.6um_101626`, and fitted a linear probe on one scroll to test on the other. It ranks joins above breaks and plain ends (AUC .745 / .786), but simple crop statistics (papyrus fraction, intensity quantiles) do almost as well on 0139 → 1451 (.735), so the bar (beat that baseline by ≥ .05 both ways) fails. What transfers is mostly "breaks look damaged". Joins vs plain ends alone: .66 as a secondary, and .55 / .60 when trained on that pair (exploratory, permutation p .055). The sealed 0332 tags were not used. See "Frozen CT model (D1, 10 Dec)".

**Status, 7 Dec 2026 (final for the fibre route):** the public fibre predictions do not mark joins either. At human-tagged fibre ends on 1451, joins match plain ends in fibre presence (FB3), fibre width (WD3), a bend of the sheet at the tag (NK3), and two-layer stacking at 38.4 µm (HF3, HF3b) and at the native 9.6 µm (HF4). At the 7 GP joins, where an overlap is known to exist, the model shows no extra horizontal-fibre layer (HF5, 9.6 µm), and whole-segment maps of fibre presence and two-layer stacking on the 28 Paris 4 segments do not single out the joins (FB1, HF1). Claude's eye on blind fibre maps of the GP joins found 1 of 7 (EYE2). Every bar was set before its test ran; all failed. See "Fibre-model tests". Label caveat: before 24 Sep 2026 breaks were saved as plain ends.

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
- **Label caveat (found 7 Dec):** the `break` tag exists only since villa #1879 (24 Sep 2026). Before that, breaks were saved as plain ends. So "plain end" is partly breaks for tags made before 24 Sep: 120 of 1310 tags on 1451, but 677 of 1252 on 0139. Every joins-vs-plain-ends result here (X1–X4 and the fibre tests below) carries this mix, mostly on 0139.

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

## Fibre-model tests (6–7 Dec): the public fibre predictions at joins
The Vesuvius Challenge publishes fibre predictions for Paris 4, 0139, 1451 and 0332 (`representations/predictions/fibers/`, lasagna fibre model). We used them as a second, learned view of the papyrus. Every bar was written down before the test ran; each test ran once.

**Reading the channels** (checked here; the format is not documented that we could find):
- Newest model (multi-channel zarr, vc-delta3d codec with an `NGI1` header, 4-D chunks, channel axis first; decode with vc-delta3d ≥ 0.3.2): channels are presence, nx, ny, width, sheet_nx, sheet_ny (uint8).
- `nx, ny` decode as `(v − 127.5) / 127.5`. They are the **xy part of a 3D unit fibre direction**. Where |(nx, ny)| ≥ .9 the fibre is horizontal and runs along the sheet (median |cos| with the mesh's horizontal tangent .99). Where it is < .4 the fibre is near-vertical.
- `sheet_nx, sheet_ny` are the xy part of the sheet normal (|cos| with the mesh normal .99; the sign convention differs from ours).
- Levels: the multi-channel zarr's `.zattrs` (`lasagna` block) names `sd2/2` as the native prediction, at scale 4 (9.6 µm for a 2.4 µm scan). `sd2/3` and `sd2/4` (19.2 and 38.4 µm) are 2× pools: mean for presence and width, a second-moment mean for the direction channels. Width is stored in base voxels (`uint8-base-voxels`).
- The older 0139 model (per-channel ome.zarr: `_presence`, `_nx`, `_ny`, blosc) follows the same convention. On traced fibres, 75–87 % read as horizontal and lie along the trace.
- At 38.4 µm the maps show the papyrus grid clearly: horizontal fibres as streaks, vertical fibres as lines 0.5–1 mm apart. Example: `results/fibre/fibre_map_example.png` (Paris 4, segment w038-045, arc 10414–10454 mm, at least 60 mm from any GP join; all-fibre presence, horizontal-fibre presence, and the depth of the horizontal layer).

| Test | What | Result | Bar | Verdict |
|---|---|---|---|---|
| FB3 | fibre presence within ±154 µm of the surface, 1–12 mm inside vs outside each tagged fibre end (an overlap should add a sheet on the inside), joins vs plain ends, 1451 | AUC .380 (joins *lower*); 0139 .477 | ≥ .65, p < .01 | fail |
| EYE2 | Claude's eye on 14 blind 60 mm windows of fibre maps (all fibres + horizontal fibres, 4 height bands) on the 3 GP spiral segments | 1 of 7 joins within 10 mm (p .94); a join marked in 3 of 8 windows that have none | ≥ 5 of 7, p < .05, false alarms ≤ 1/3 | fail |
| WD3 | fibre width (model channel) 1–12 mm on each side of a tagged fibre end: two glued sheets come from different strips, so width could change across a join, 1451 | AUC .514 (joins vs plain ends) | ≥ .65, p < .01 | fail |
| NK3 | sheet-normal kink at the tag (the upper sheet's edge is a step), angle between model normal and surface normal within 1 mm vs 3–12 mm, 1451 | AUC .463; the kink marks breaks instead (breaks vs ends .635, p .005) | ≥ .65, p < .01 | fail |
| HF3 | two separate horizontal-fibre layers along the normal (±154 µm; model level 4, 38.4 µm), 1–12 mm inside vs outside the tag, 1451 | AUC .434 (joins vs plain ends), .473 vs breaks; 0139 .599 (not the primary) | ≥ .65, p < .01, and ≥ .55 vs breaks | fail |
| HF3b | the same, two-sided: the overlap can lie on either side of the tag (a lower sheet's fibre seems to end where the upper sheet covers it) | AUC .475 vs plain ends, .522 vs breaks | same | fail |
| HF4 | HF3 repeated at the model's native 9.6 µm, 1451 | AUC .481 vs plain ends (p .637); .646 vs breaks only because breaks sit below plain ends (.345) | ≥ .65, p < .01, and ≥ .55 vs breaks | fail |
| HF5 | sanity check at the 7 GP joins, where an overlap exists: extra two-layer H-fibre points within 12 mm vs 20-35 mm, against 7 controls 80 mm away, 9.6 µm | AUC .265 (p .936); more layering at 1 of 7 joins | AUC ≥ .80, p < .05, and ≥ 5 of 7 joins | fail |
| FB1 | fibre presence within ±154 µm of the 28 Paris 4 spiral segments (38.4 µm): higher over the 7 GP joins (extra sheet), lower at tears | GP-join AUC .421; tear AUC .340 | join AUC ≥ .80 and tear AUC ≤ .60 | fail |
| HF1 | two separate horizontal-fibre layers along the normal at the same nodes (38.4 µm) | GP-join AUC .595; tear AUC .357 | join AUC ≥ .80 and tear AUC ≤ .60 | fail |

- **Resolution (noted before HF3 was scored):** at 38.4 µm two sheets about 57 µm apart are only 1.5 voxels apart, with the layer between them pooled in. So HF3 can hardly resolve an overlap. HF4 repeats HF3 at the native 9.6 µm. HF5 asks the prior question: do the 7 GP joins, where an overlap exists, show the layering at 9.6 µm? Both were registered before HF3 had a result.
- **HF3:** at 38.4 µm only 3–4 % of points on 1451 show two separate horizontal layers, in every class. Breaks show more layering just inside the end than plain ends do (0139 AUC .658, p .001), probably from damage.
- **WD3:** the width channel is almost flat at these tags (class medians 78–79 base voxels, about 190 µm; median change 1 unit), so it carries little sheet-to-sheet difference here.
- **EYE2:** the clear straight lines in the fibre maps are air cracks. Many repeat once per turn (25–32 mm apart in this inner part of the roll). Joins were not recognisable by eye.
- **After the key was opened** (not evidence): in 4 join windows the join lies on a straight vertical line that runs through all bands. But vertical fibre lines are everywhere, so this cannot be told from chance without fresh data.
- **Straight vertical lines (post hoc, GP only, not evidence):** a straightness score for vertical-fibre lines put 3 of 6 GP join columns in the top 2.5 % of their windows, but taking the best spot within ±1 mm inflates such ranks; against a null with the same local-max step the result is p .10. Not significant, so no registered test was built on it.
- **EYE3 not run:** an unblinded look at one GP join in a 19.2 µm GP render showed an irregular vertical edge 0.5–2.5 mm from the join arrow, but the same 60 mm window holds 4–5 other vertical cracks that look the same. A blind eye test would repeat EYE1. A striation-continuity test at 19.2 µm was not run either: E1 already tested H-fibre continuity on these segments and failed at every crack.
- **TL1 dropped before running (label geometry, no CT):** the plan was to ask whether a join tag's neighbours on the same vertical line of fibre ends are also join tags. A skeptic review stopped it. Since villa #1815 (17 Sep), VC3D draws seams from the tags, so annotators can tag along them and a pass would be circular (only 48 of 1310 tags on 1451 are older). And vertical traces lean 0.16–0.27 mm in xy per mm of height, so the pre-set on-line box would miss true lines.

## Frozen CT model (D1, 10 Dec)
Registered before the model was downloaded or any crop fetched. One run. Code `code/dino/`, numbers `results/dec10_dino/`.
- **Items:** every horizontal-fibre tag on PHerc 0139 and 1451 whose fibre file is dated on or after 24 Sep 2026 (villa #1879, when "break" became its own tag): 0139 kol 43 / break 141 / end 136; 1451 kol 66 / break 403 / end 175. All 964 crops built, 0 failures (`items.csv`).
- **Features:** 128³ voxels of the 2.399 µm volume's level 2 (9.6 µm) centred on the tag, robust per-crop normalisation (the model's own), frozen teacher of `scrollprize/dinovol_ps8_9.6um_101626` (24.5 M parameters). Feature = mean of the central 2³ and 6³ patch tokens plus the CLS token, averaged with the z-flipped crop.
- **Probe:** standardise, logistic regression (C 0.1, balanced), train on one scroll, test on the other.

| Test | Result | Bar | Verdict |
|---|---|---|---|
| D1 0139 → 1451, joins vs breaks + ends | AUC .745 (p 3e-11); crop-statistics baseline .735 | ≥ .70, combined p < .01, ≥ .05 above baseline both ways | fail (margin .010) |
| D1 1451 → 0139 | AUC .786 (p 8e-10); baseline .694 | same | (margin .092) |

- **Secondary:** joins vs breaks .782 / .911, joins vs plain ends .660 / .655. Within one scroll (5-fold): 0139 .667, 1451 .898, and 1451 with one annotator only .930. Within a scroll the probe can learn the annotators' own habits, so these numbers are not evidence of a join signature.
- **Exploratory, after the fail (not a test):** a probe trained on joins vs plain ends only reaches .553 / .595 across scrolls (baseline .427 / .499). Against 200 label permutations the weaker direction has p .055. Too weak to spend the sealed 0332 tags on, so `confirm332.py` was not run.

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
- `code/fibre/`: the fibre-model tests (6–7 Dec): channel check `fbsem.py`, `fb3.py`/`fb3an.py`, `eye2_build.py`, `wd3.py`, `hf3.py`/`hf3an.py`/`hf3b.py`, `fb1.py`/`fb1an.py`, `hf1.py`/`hf1an.py`, the post-hoc explorations `hmap.py` and `vline_explore*.py`, and the sealed-0332 item draw `x332_prep.py` / surface builder `x332batch.py` (not run). `results/dec7/`: outputs, EYE2's answers and key, and SHA-256 of the answers, key and sealed item list.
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
- **villa** `fiber_uv_kollesis.py` and **VC3D** FiberMapKollesis (villa #1815, skyward7187): related seam tools. FiberMapKollesis reads the kollesis tags back as vertical seams and predicts untagged seams from sheet lengths, the same idea as our sheet-width chain (G2, O14, FC1). Fibre-end tags: villa #1810, #1815, #1879.
- **Vesuvius Challenge** fibre predictions (`representations/predictions/fibers/`) used in the fibre-model tests.

Code: MIT. Data derived from Vesuvius Challenge open data: CC BY-NC 4.0.
Developed with AI assistance under my direction.
