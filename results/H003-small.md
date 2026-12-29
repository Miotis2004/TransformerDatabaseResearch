# H003 tier results | local digits pilot

4,500 evaluations. Each row pools 300 paired trials per method.

Times are milliseconds. Read, update and paired total are medians. P95 is the read time. Recall measures overlap with the dense top ten. L1 is mean vote error. A dash means the index does not expose its scan count.

Archive SHA-256 `b81c2f9655614525f582587ab836cd59d3bcafeb604e88f7eca1c5227c04b7cc`

## digits | 256 records

| Policy | Accuracy % | Recall % | Worst recall % | Scanned % | L1 | Read | Update | Total | P95 | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 95.00 | 100.00 | 100 | 100.00 | 0 | 0.0265 | 0.0019 | 0.0285 | 0.1334 | 1.00× |
| adaptive | 95.00 | 100.00 | 100 | 100.00 | 2.121e-16 | 0.0979 | 0.0759 | 0.1846 | 0.2626 | 0.15× |
| kd_approx | 95.00 | 100.00 | 100 | – | 1.251e-06 | 0.1090 | 0.0020 | 0.1111 | 0.2834 | 0.26× |
| spherical10 | 89.00 | 68.67 | 0 | 12.45 | 0.1575 | 0.0456 | 0.0759 | 0.1252 | 0.1506 | 0.23× |
| spherical5 | 88.67 | 68.20 | 0 | 12.26 | 0.1643 | 0.0456 | 0.0759 | 0.1258 | 0.1716 | 0.23× |

## digits | 512 records

| Policy | Accuracy % | Recall % | Worst recall % | Scanned % | L1 | Read | Update | Total | P95 | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 97.33 | 100.00 | 100 | 100.00 | 0 | 0.0320 | 0.0019 | 0.0340 | 0.0710 | 1.00× |
| adaptive | 97.33 | 99.87 | 90 | 86.53 | 1.751e-06 | 0.1223 | 0.0801 | 0.2183 | 0.3061 | 0.16× |
| kd_approx | 97.33 | 100.00 | 100 | – | 1.256e-05 | 0.1118 | 0.0019 | 0.1142 | 0.2776 | 0.30× |
| spherical10 | 94.67 | 80.80 | 10 | 12.44 | 0.07301 | 0.0471 | 0.0801 | 0.1299 | 0.1428 | 0.26× |
| spherical5 | 92.00 | 62.63 | 0 | 6.25 | 0.1284 | 0.0461 | 0.0801 | 0.1299 | 0.1395 | 0.26× |

## digits | 1,024 records

| Policy | Accuracy % | Recall % | Worst recall % | Scanned % | L1 | Read | Update | Total | P95 | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 97.33 | 100.00 | 100 | 100.00 | 0 | 0.0419 | 0.0020 | 0.0440 | 0.1511 | 1.00× |
| adaptive | 97.33 | 99.97 | 90 | 92.72 | 6.388e-07 | 0.1536 | 0.0883 | 0.2642 | 0.3723 | 0.17× |
| kd_approx | 97.33 | 100.00 | 100 | – | 0.0001103 | 0.1327 | 0.0020 | 0.1352 | 0.3221 | 0.33× |
| spherical10 | 97.00 | 90.83 | 10 | 12.39 | 0.02733 | 0.0558 | 0.0883 | 0.1473 | 0.1869 | 0.30× |
| spherical5 | 96.33 | 77.77 | 10 | 6.25 | 0.04247 | 0.0498 | 0.0883 | 0.1434 | 0.1530 | 0.31× |
