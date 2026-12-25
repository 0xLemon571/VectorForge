# Application evaluation (real embeddings)

17,325 posts indexed, 500 held-out posts as queries, D=384, cosine, K=10, nlist=132, seed 0, latency = median of 5 passes, one query per call (index search only; the text-embedding step is excluded).

Exact search: 1.604 ms/query, same-topic@10 = 0.680.

| nprobe | scanned | recall@K | same-topic@K | ms/query | speedup | pass spread |
|---|---|---|---|---|---|---|
| 1 | 0.8% | 0.540 | 0.649 | 0.054 | 29.92x | 19% |
| 2 | 1.5% | 0.700 | 0.665 | 0.073 | 21.85x | 9% |
| 4 | 3.0% | 0.831 | 0.676 | 0.097 | 16.48x | 6% |
| 8 | 6.1% | 0.923 | 0.683 | 0.130 | 12.29x | 3% |
| 16 | 12.1% | 0.970 | 0.680 | 0.201 | 7.96x | 4% |
| 32 | 24.2% | 0.990 | 0.680 | 0.346 | 4.63x | 19% |
| 64 | 48.5% | 0.998 | 0.680 | 0.592 | 2.71x | 48% |

`pass spread` = (slowest - fastest pass) / median pass; above about 50% the latency in that row is unreliable.

## Hand-written text queries (real model, K=5, nprobe=8)

Mean on-topic fraction: IVF 0.957, exact 0.943; mean overlap of IVF with exact 0.971. Median per query: embedding 5.7 ms, IVF search 0.52 ms, exact search 1.62 ms (medians, because a few queries are slow outliers).

| query | IVF on-topic | exact on-topic | overlap |
|---|---|---|---|
| how do rockets reach orbit | 1.00 | 0.80 | 0.60 |
| best way to treat a bad headache | 1.00 | 1.00 | 1.00 |
| encrypting email with public keys | 1.00 | 1.00 | 1.00 |
| which graphics card renders 3D polygons fastest | 0.80 | 0.80 | 1.00 |
| how to fix a leaking engine on my motorcycle | 1.00 | 1.00 | 1.00 |
| who will win the hockey playoffs | 1.00 | 1.00 | 1.00 |
| baseball pitcher's batting average this season | 1.00 | 1.00 | 1.00 |
| arguments for and against the existence of god | 1.00 | 1.00 | 1.00 |
| gun control laws and the second amendment | 1.00 | 1.00 | 1.00 |
| conflict in the middle east and israel | 1.00 | 1.00 | 1.00 |
| used monitor for sale, asking price | 0.80 | 0.80 | 1.00 |
| configuring X windows on unix | 1.00 | 1.00 | 1.00 |
| windows 3.1 driver installation problem | 0.80 | 0.80 | 1.00 |
| electronic circuit design with resistors and transistors | 1.00 | 1.00 | 1.00 |
