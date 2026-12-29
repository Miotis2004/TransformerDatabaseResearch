# Transformer Database Research | Experiment log

This log records the question, protocol, outcome and decision for each experiment. The linked tier tables are part of this document. Each includes every tested policy and tier, classification accuracy, mean and worst top-ten recall, timing and speedup.

| Study | Evidence | Tier tables | Decision |
|---|---|---|---|
| H001 | Windows CPU, 1 seed, 2,800 evaluations | [7 tiers × 4 methods](results/H001.md) | No policy passed both large tiers |
| H002 | Windows CPU, 3 seeds, 63,000 evaluations | [7 tiers × 30 methods](results/H002.md) | Three policies passed both large tiers |
| H003 | Development CPU, 3 seeds, 4,500 evaluations | [3 digits tiers × 5 methods](results/H003-small.md) | Correctness passed, exploratory only |
| H003 | Windows CPU, 3 seeds, 12,000 evaluations | [8 tiers × 5 methods](results/H003.md) | Only 59,000 cleared the screen |
| H004 | Development CPU, 3 seeds, 1,800 evaluations | [2 digits tiers × 3 methods](results/H004-small.md) | Smoke check passed |
| H004 | Windows CPU, 3 seeds, 135,000 evaluations | [3 tiers × 3 methods, by seed](results/H004.md) | Packed recovered setup in 5 of 9 runs. Zero runs passed the full screen |

### Reading the results

Each seed contributes 100 queries per tier. One paired operation replaces a record then reads context. Speedup is the dense median paired time divided by the policy median paired time within that run. H001 used gathered dense vectors. H002 and H003 use contiguous dense controls. H004 instead reports per-seed cumulative speedup including setup and uses full-scan counts in its appendix. Do not compare raw times across machines. These pilots test retrieval over PCA vectors, without transformer training.

## H001 | Does adaptive traversal beat exhaustive scoring?

[Protocol](h001/README.txt) · [Findings](h001/FINDINGS.md)

The 10% budget preserved classification within two points at both large MNIST tiers, but at 32,768 it recovered only 82.9% of dense neighbors and took 4.044 ms against 3.229 ms dense. Certified traversal recovered all ten but examined 97.18% of records. Split the two guarantees and vectorize routing in H002.

## H002 | Is geometry or execution the limiting factor?

[Protocol](H002.md)

The screen required at least 95% recall, at most two points of accuracy loss and faster paired operations at both 16,384 and 32,768 MNIST records.

| Policy | Recall at 16,384 | Speedup | Recall at 32,768 | Speedup |
|---|---:|---:|---:|---:|
| Median 10% | 97.10% | 1.08× | 98.27% | 1.22× |
| Spherical 5% | 95.70% | 1.51× | 96.80% | 1.86× |
| Spherical 10% | 98.53% | 1.18× | 98.83% | 1.33× |

All three cleared the screen individually across seeds at both sizes. Spherical 5% recovered only three neighbors on its worst 32,768-record query. With median partitions and boxes, top-ten certification scanned 30.71% versus 76.90% for vote certification at that size. Investigate selective expansion before paying the cost of full certification.

## H003 | Can adaptive expansion improve the worst queries?

[Protocol and frozen thresholds](H003.md)

Development-only digits run. Adaptive recall ranged from 99.87% to 100%, but the policy scored 86.53% to 100% of records on average and was slower than dense at all three sizes. The 59,000-record synthetic check exercised code paths only. It cannot establish MNIST performance. The Windows results below determine the decision.

### H003 Windows evaluation

The archive contained all 24 stages. All three source hashes matched. Recomputing the summary from paired trials reproduced all 40 policy-by-tier rows. **The primary hypothesis failed the three-tier screen.** Only adaptive at 59,000 passed all four thresholds. Accuracy matched contiguous dense in aggregate at each decision tier.

| MNIST | Mean / minimum recall | Accuracy | Mean scored | Full scans / 300 | Median paired ms, adaptive / dense | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 16,384 | 99.07% / 80% | 95.33% | 20.15% | 31 | 0.5615 / 0.5071 | 0.90× |
| 32,768 | 99.40% / 80% | 95.33% | 12.69% | 3 | 0.8589 / 0.9506 | 1.11× |
| 59,000 | 99.57% / 70% | 95.67% | 8.35% | 2 | 1.2703 / 1.6731 | 1.32× |

| MNIST | Seed 4107 recall / speedup | Seed 5107 | Seed 6107 |
|---:|---:|---:|---:|
| 16,384 | 98.6% / 1.07× | 98.9% / 0.87× | 99.7% / 0.76× |
| 32,768 | 99.0% / 1.16× | 99.3% / 1.10× | 99.9% / 1.04× |
| 59,000 | 99.6% / 1.97× | 99.8% / 1.23× | 99.3% / 1.50× |

At 16,384, adaptive P95 reads took 3.131 ms versus 0.582 ms dense. At 32,768, the adaptive median improved while mean paired time rose to 0.999 ms from 0.964 ms. At 59,000, mean paired time fell to 1.298 ms from 1.742 ms. Median tree construction and calibration took 775 and 1,247 ms respectively, excluded from speedup. At that observed mean saving the estimated setup break-even is about 4,600 paired operations. Each seed ran only 100, so durability of that saving is unknown.

**Decision.** Retain the 59,000 result as a scale-specific finding. Test whether contiguous fallback instead of finishing through scattered leaves reduces tail cost. Include the extra cost of maintaining packed vectors, independent held-out queries, and long streams that reach setup break-even. Do not infer transformer performance or sublinear scaling from these PCA trials.

## H004 | Does the adaptive index pay for itself?

[Protocol and decision criteria](H004.md)

The development digits run verified packed fallback against original H003 outputs. At 1,024 records both adaptive methods recovered 99.5–99.7% of neighbors across seeds. Packed reduced P95 read time in all three seeds at this size, but neither method recovered setup costs within 100 operations. Separate synthetic checks exercised 5,000 replacements at 1,024 records and ten at 262,144. These checks are excluded from performance claims.

The full Windows decision requires 5,000 replacements per seed at 59,000 MNIST records and 131,072 and 262,144 CoverType records. Record cumulative break-even, quality, late-window drift and P95 changes separately.

### H004 Windows evaluation

All nine stages completed. The four source hashes matched. Recalculation from the raw rows reproduced all 27 summaries and 270 timing windows. The packed path preserved the original policy’s measured recall and classification accuracy and reduced cumulative time in all nine runs.

| Tier | Packed cumulative speedup across seeds | Setup recovered by 5,000 | Full screen passes |
|---|---:|---:|---:|
| MNIST 59,000 | 0.855×–0.996× | 0/3 | 0/3 |
| CoverType 131,072 | 1.169×–2.077× | 3/3 | 0/3 |
| CoverType 262,144 | 0.960×–2.004× | 2/3 | 0/3 |

At 131,072 records the first observed break-even checkpoints were 2,000, 3,000 and 1,500 operations for seeds 4107, 5107 and 6107, respectively. At 262,144 records they were 2,000 and 4,000 for seeds 5107 and 6107. Checkpoints are sampled every 500 operations.

Every CoverType seed missed the 70% minimum individual recall threshold. Across the two CoverType tiers, nine queries recovered zero of the dense top ten. At 262,144 records, seed 5107 delivered 2.004× cumulative speedup and 99.53% mean recall with a worst query of zero. Packing helped cumulative time, but read-tail improvement varied. On MNIST seed 4107, P95 fell from 11.923 to 2.790 ms compared with original, and dense took 1.987 ms.

**Decision.** H004 establishes that packed fallback reduces cumulative cost over the original adaptive implementation on this workload. No configuration cleared the full screen. The next hypothesis should target premature early stops and evaluate worst-case recall before extending scale. Results use PCA features and a random CoverType split within the same dataset.

## Maintenance

Append a protocol entry before each new experiment. After receiving an archive, verify the stage manifest, source hashes, paired rows and per-seed outcomes. Generate a new tier appendix with tier_report.py, then update the evidence table and record the interpretation and next decision. Preserve prior outcomes, including failed screens and development-only runs. Use a distinct filename for a rerun. Commit aggregate tables only.
