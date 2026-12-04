# splits/sirta_2023

Window lists for SIRTA 2023. Every list gives each window by its **first future frame**
(`YYYY-mm-dd HH:MM:SS`, Europe/Paris local time); a window is that frame's 8 predecessors and itself plus
its 7 successors, at two-minute cadence. No SIRTA measurements are stored here.

| File | Windows | What it is |
|---|---|---|
| `Train_Tr0p80-Val0p10-Test0p10-Frame-2x8-to-2x8.txt` | 107,454 (107,460 lines; 6 repeated) | training list |
| `Valid_Tr0p80-Val0p10-Test0p10-Frame-2x8-to-2x8.txt` | 13,426 | validation list |
| `Test_Tr0p80-Val0p10-Test0p10-Frame-2x8-to-2x8.txt` | 13,426 | test list |
| `test_subset_ids.csv` | 1,998 | the matched test subset used by the comparison in GenAI-CUEE/single-stage-joint-diffusion (`dataset_index`, `timestamp_local` = first future frame) |
| `test_clean_1754.csv` | 1,754 | **PVMM's evaluation set**: the windows of `test_subset_ids.csv` that lie on days in neither the training nor the validation list, and whose 16 frames are exactly two minutes apart |
| `test_clean_1754_rebuild_excluded.csv` | 73 | the windows of `test_clean_1754.csv` that a dataset built from SIRTA's re-issued (February 2025) files lacks, with the frame role that is missing (`target`, `input`, `origin`) |

The three `*_Tr0p80-…` lists and `test_subset_ids.csv` are copied from
[GenAI-CUEE/single-stage-joint-diffusion](https://github.com/GenAI-CUEE/single-stage-joint-diffusion)
(`splits/sirta_2023/`, commit `876e7e5`). PVMM was trained on the training list exactly as shipped: the copy
used for training has the same lines (it differed only in Windows line endings).

## Why a clean subset

The lists split each month chronologically, so some days contribute windows to more than one list: 11 of
the 43 test days also appear in the training list (every test day shared with validation is also shared with
training). `test_clean_1754.csv` removes the 233 windows of the 1,998 subset that lie on those days, and the
11 windows that span a skipped frame or a night. What remains covers 32 days, none of them seen in training.

`test_clean_1754.csv` columns: `key_first_future`; `dataset_index` (the window's index in
`test_subset_ids.csv`); `k_issue`, the clear-sky index I / max(I_clr, 1) at issue time (the last history
frame); and `tertile` of `k_issue` (1 = overcast, k < 0.5269; 2 = variable; 3 = clear, k ≥ 1.0630; edges
computed over all 12,906 test windows). Tertile counts 553 / 588 / 613.
