# Number trace for text added in the v2 presentation pass

**22/22 OK**

| Claim | Text | Recomputed | Status | Source |
|---|---|---|---|---|
| C pool errors | 98 | 98 | OK | results/combined/analysis |
| C errors MSP>=0.9 | 37 | 37 | OK | results/combined/analysis |
| C mening->pit among them | 20 | 20 | OK | results/combined/analysis |
| S pool errors | 92 | 92 | OK | results/sartaj/analysis |
| S errors MSP>=0.9 | 33 | 33 | OK | results/sartaj/analysis |
| S mening->pit among them | 12 | 12 | OK | results/sartaj/analysis |
| C test mening->pit MSP>=0.9 images | 15 | 15 | OK | signals pkl |
| ... duplicate groups | 7 | 7 | OK | manifest.csv |
| C pool correct | 2007 | 2007 | OK | pkl |
| C LR extra errors range | (0, 2) | (0, 2) | OK | decision_level.csv |
| C LR none significant | 0 | 0 | OK | same |
| C LR Jaccard range | (0.82, 0.95) | (np.float64(0.82), np.float64(0.95)) | OK | same |
| C errors per model | (64, 98) | (64, 98) | OK | same |
| C U fewer range | (7, 29) | (7, 29) | OK | same |
| C S_var fewer range | (7, 19) | (7, 19) | OK | same |
| S s1 LR range | (5, 7) | (5, 7) | OK | same |
| S s1 LR significant only at 0.9 | [0.9] | [0.9] | OK | same |
| S s1 CF range | (7, 12) | (7, 12) | OK | same |
| S s1 CF significant at all 3 | 3 | 3 | OK | same |
| S s2 LR min | -7 | -7 | OK | same |
| C notumor dup 91.5% | 91.5 | 91.5 | OK | duplicate_structure.csv |
| replay max |logit diff| < 1e-5 | True | True | OK | replay_check.json |
