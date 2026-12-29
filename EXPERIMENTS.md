# Transformer Database Research | Experiment log

This log records the question, protocol, outcome and decision for each experiment. The linked tier tables are part of this document. Each includes every tested policy, dataset size, digit accuracy, mean and worst top-ten recall, scan fraction, vote error, read and update times, paired time, tail latency and speedup.

| Study | Evidence | Tier tables | Decision |
|---|---|---|---|
| H001 | Windows CPU, 1 seed, 2,800 evaluations | [7 tiers × 4 methods](results/H001.md) | No policy passed both large tiers |
| H002 | Windows CPU, 3 seeds, 63,000 evaluations | [7 tiers × 30 methods](results/H002.md) | Three policies passed both large tiers |
| H003 | Development CPU, 3 seeds, 4,500 evaluations | [3 digits tiers × 5 methods](results/H003-small.md) | Correctness passed, full Windows run pending |

### Reading the results

Each seed contributes 100 queries per tier. One paired operation replaces a record then reads context. Speedup is the dense median paired time divided by the policy median paired time within that run. H001 used gathered dense vectors. H002 and H003 use contiguous dense controls. Do not compare raw times across machines. These pilots test retrieval over PCA vectors, without transformer training.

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

Development-only digits run. Adaptive recall ranged from 99.87% to 100%, but the policy scored 86.53% to 100% of records on average and was slower than dense at all three sizes. The 59,000-record synthetic check exercised code paths only. It cannot establish MNIST performance. The Windows decision remains open.

## Maintenance

Append a protocol entry before each new experiment. After receiving an archive, verify the stage manifest, source hashes, paired rows and per-seed outcomes. Generate a new tier appendix with tier_report.py, then update the evidence table and record the interpretation and next decision. Preserve prior outcomes, including failed screens and development-only runs. Use a distinct filename for a rerun. Commit aggregate tables only.
