H001 | Can a dynamic summary tree skip enough work to be useful?
Windows 11 x64 / Python 3.12 / CPU. No API key, cloud compute, GPU or admin rights.
Extract the ZIP into a writable folder. Open PowerShell in that folder.
Run .\Run-H001.cmd for both datasets. For only the small check run .\Run-H001.cmd --small
The launcher creates an isolated .venv and installs binary packages from PyPI.
First use needs internet. Allow several minutes including setup. The full run
downloads the Keras MNIST archive (~11 MB) to this directory. If interrupted
during setup, rerun the same command. Results are local. Send H001-results.zip
after PASS. A new run overwrites that archive. If the second dataset fails, the
first checkpoint alone is insufficient. See run.json completed stages.

QUESTION AND SCOPE
This is a falsification pilot for adaptive retrieval over changing data. It tests
geometry, not a trained transformer or semantic truth. The benchmark uses
scikit-learn's UCI optical digits (8x8) and MNIST (28x28) with independent digit
labels. Training examples are the hub, test examples the changing queries.
Sources: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html
https://keras.io/api/datasets/mnist/
Data are loaded locally and not included in either ZIP. One machine, one seed,
100 held-out queries per size, all methods see the same active records.
PCA fits only the initial smallest hub per dataset. 32 normalized coordinates,
float64. Keys remain frozen within each dataset. Labels are one-hot values
for voting, never routing features. Dense weights are exp(32*(cosine-1)).
Each query follows a randomly selected record removal and a fresh insertion.
The tree splits at medians on the highest variance coordinate until <=48 items
at build. Split boundaries stay frozen. Replacement routes both paths and
refreshes boxes, counts and sums. There is no balancing guarantee under drift.
At each size end every node is checked against its active records.

METHODS
dense: exhaustive exact search and weighted vote.
one_leaf: greedily choose a single child by query dot mean. A local search
control, not a fixed-degree graph. Leaf occupancy changes with updates.
budget10: best-first expansion by mean score until at least 10% of active
items have been scored, rounded up to whole leaves. No quality guarantee.
certified: same traversal, but stop only when no unseen key can enter top 10
and the L1 vote error is bounded by .02. For unit vectors, a box at minimum
distance r has similarity <= 1-r^2/2. Each unseen subtree contributes at most
count*exp(32*(bound-1)) mass. If unseen mass <= U and observed mass is M,
normalized vote L1 error <= 2U/(M+U). This follows because the full vote
mixes the observed and unseen distributions, whose L1 distance is at most 2.
Bounds include numerical slack. Every certified result is checked against dense.
No constant-time arbitrary-query attention is assumed. Summary trees guide
search here. A flat fixed-query accumulator would answer a different question.

INTERPRETATION
accuracy = digit vote accuracy. recall = mean top-10 overlap with dense.
l1 = mean absolute vote vector difference summed over classes. scanned excludes
summary nodes. read_ms includes routing, leaf gathering, scoring and voting.
update_us includes the raw slot write and, for trees, delete/insert maintenance.
All tree methods share that measured update. Timings exclude PCA, download,
external disk I/O and audit. Raw dense uses a live ID array and gathers vectors.
CPU NumPy vs Python tree timings describe this prototype, not hardware limits.
No production claims. summary.csv gives means for quality and median timings.
queries.csv has individual trials. Charts use log time axes. Versions and
fingerprints are recorded in run.json. Keep the original ZIP to rerun.

Provisional screen at 16,384 and 32,768: seek >=95% neighbor recall, <=2
percentage points accuracy loss vs dense, and lower median mixed cost
(read_ms + update_us/1000 for one replacement per read). Compare the same
method across both sizes. Also check p95, scan fraction and error tails.
A low scan fraction with poor time suggests optimizing the implementation.
Near-full scans despite certification suggest weak bounds. High accuracy with
poor recall cannot support a relationship preservation claim. With only 100
queries these thresholds guide further investigation, not significance tests.
Next steps if promising: repeated seeds, contiguous dense and optimized ANN
controls, semantic embeddings, true capped graphs, changing fan-out and drift.
