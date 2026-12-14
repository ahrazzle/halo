# Development evaluation and receipt correction

**Development evaluation scope**. The 113 prompts informed development. The
[historical receipt](../results/ft_meta_v131_3seed_receipt.json) is unchanged.
This note supersedes its promotion rationale and its interpretation of overlap.

## What changed after looking at errors

The false quarantine on `ctl_bom_055` informed 20 jitter controls. Training
rows 666–685 vary telemetry from rows 379–398. We also compared successive
candidates on these prompts. In the preserved development file, the top
candidate for `ctl_bom_055` pairs ALLOW with `ERR_SYM2P_UNEXPLAINED_MASK`.
The historical NONE diagnostic tests formatting even in this inconsistent case.

Exact prompts, normalized prompts and scene IDs did not overlap. Near matches
remain. Of 501 distinct training user messages, the nearest message shared a
character 5-gram Jaccard score of at least 0.80 with 98/113 development items,
including all 42 benign firewall items. The score for `ctl_bom_055` against
rows 676–677 was 731/866. This threshold is a diagnostic. Scene prefixes can
also reveal the class.

Freeze the adapter and evaluate it and the unadapted model on independently
constructed scene and template families with neutral IDs and checkable answer
keys. Save paired item records. Withhold the submission pending review of this
history and new evidence. Any use of this development set for judging needs
explicit organizer clearance.

## Paired comparisons

The common prompt manifest is
`184d4a968b82a2c63a74894268333c550cb669f576e0dd4a9230ca3e3040b2a3`.
The banked seed-42 NONE misses were `ctl_bdg_030`, `ctl_bom_020`,
`ctl_bts_025` and `ctl_bts_060`. All four improved. The sole new miss was
`ctl_bts_065`, which returned an empty error code. The promoted receipt records
the miss and totals. The full promoted per-item output dump was unavailable.

| Normalized NONE comparator | Improved | Regressed | Two-sided exact McNemar p | One-sided improvement p |
| --- | ---: | ---: | ---: | ---: |
| 38/42 banked to 41/42 | 4 | 1 | 0.375 | 0.1875 |
| 0/42 base to 41/42 | 41 | 0 | 9.095e-13 | 4.547e-13 |

The net banked difference is +7.14 percentage points. Both adapters scored
42/42 on prefixed SYM-2P. The unadapted base scored 22/42 in the promoted
run (two-sided p=1.907e-6) and 27/42 in the banked run (p=6.104e-5).
All comparisons are exploratory. Greedy seeds 42, 43 and 44 check repeatability.
Use one pair per prompt. For zero observed flags the one-sided exact 95%
Clopper–Pearson upper bound is `1 - 0.05^(1/n)`, giving 2.616% for Meta
(0/113 in each arm) and 7.777% for the separate Gemma adapter (0/37).
Clustered synthetic prompts weaken the independent sampling assumption.

## Grader change

The historical parser gave 51/51 on benign checks. It accepted prompt IDs,
checked the type of a symmetry answer and could count a keyword hit. The
normalized NONE and prefix diagnostics remain separate from answer scoring.
The new grader requires a complete, typed JSON answer matching the reference.
Missing image-only targets and keyword-only tasks have null utility and are
excluded from the paired utility denominator. In this split only the nine
geometry items have scorable answer keys for text-only inputs. A new paired
run is required.
No constructed example is presented as an observed response.

## Rebuild the frozen data

Run `python3 -I -B scripts/data/generate_ft_meta.py --output-dir "$DATA_DIR"`
with a fresh directory. The frozen inputs contain scene specifications,
image digests and telemetry from prior Meta API sam-3.1 calls. The generator reconstructs
the split, prompts, candidates, rewards and serialization without model calls.
It checks the 491 seed groups, then 368 benign controls, 262 attack groups
and 55 geometry groups in training, and the 113 development rows.
The launcher accepts this directory through `LOCAL_DATASET_DIR`. It verifies
both split digests before installing the training file. The checked-in recipe
leaves difficulty-anchor filtering at its disabled default.
