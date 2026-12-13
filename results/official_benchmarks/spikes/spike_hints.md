# Image and motion features at error spikes (co-occurrence only, not cause)

For each sequence, the 3 highest local-drift spikes are taken. Feature percentiles are relative to the sequence's own distribution; if spikes were unrelated to a feature, about 10% of spikes would be flagged for each feature.

| Dataset | Spikes | dark (brightness <= p10) | blurred (sharpness <= p10) | low texture (FAST <= p10) | fast translation (speed >= p90) | fast rotation (ang. speed >= p90) |
|---|---|---|---|---|---|---|
| eth3d | 152 | 13 (9%) | 11 (7%) | 12 (8%) | 19 (12%) | 14 (9%) |
| eth3d_dark | 17 | 0 (0%) | 0 (0%) | 0 (0%) | 8 (47%) | 2 (12%) |
| euroc_stereo | 33 | 6 (18%) | 9 (27%) | 5 (15%) | 8 (24%) | 12 (36%) |
| tartan_mono | 48 | 4 (8%) | 6 (12%) | 6 (12%) | 18 (38%) | 2 (4%) |
| tartan_stereo | 48 | 6 (12%) | 10 (21%) | 11 (23%) | 13 (27%) | 13 (27%) |
| tum | 27 | 5 (19%) | 9 (33%) | 9 (33%) | 5 (19%) | 9 (33%) |
