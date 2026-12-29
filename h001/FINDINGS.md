# H001 pilot findings

The Windows CPU run used Python 3.12.3, NumPy 2.6.0 and scikit-learn 1.10.0. The input script SHA-256 was ad56e0c473f1840c53e5c79fd282c4907bb95be706785c3f1c2efa3e1b0f2e69 (LF). The run covered three digits sizes and four MNIST sizes, with 100 paired queries per size and four policies. The following aggregates were calculated from the individual Windows trials. Mixed time is the median of each paired query plus one replacement.

| MNIST size | Policy | Accuracy | Top-10 recall | Scanned | Mixed ms |
|---:|---|---:|---:|---:|---:|
|16384|Dense|94%|100%|100%|1.708|
|16384|One leaf|80%|16.4%|0.20%|0.225|
|16384|Budget 10|93%|80.0%|10.15%|2.115|
|16384|Certified|94%|100%|97.48%|19.470|
|32768|Dense|95%|100%|100%|3.229|
|32768|One leaf|80%|12.4%|0.10%|0.243|
|32768|Budget 10|93%|82.9%|10.06%|4.044|
|32768|Certified|95%|100%|97.18%|41.520|

No tree policy met the joint screen at both sizes. Budget 10 missed all ten neighbors twice in 100 queries at the largest size. The certified policy recovered them all but opened most leaves. The pilot cannot separate the two stopping constraints or establish whether Python traversal dominates scoring. H002 tests both explanations. H001 had one seed and used a gathered dense baseline.
