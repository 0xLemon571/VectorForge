# Application evaluation (real embeddings)

17,325 posts indexed, 500 held-out posts as queries, D=384, cosine, K=10, nlist=132, seed 0, latency = median of 5 passes, one query per call (index search only; the text-embedding step is excluded).

Exact search: 1.672 ms/query, same-topic@10 = 0.680.

| nprobe | scanned | recall@K | same-topic@K | ms/query | speedup | pass spread |
|---|---|---|---|---|---|---|
| 1 | 0.8% | 0.540 | 0.649 | 0.113 | 14.75x | 21% |
| 2 | 1.5% | 0.700 | 0.665 | 0.152 | 10.98x | 2% |
| 4 | 3.0% | 0.831 | 0.676 | 0.228 | 7.34x | 9% |
| 8 | 6.1% | 0.923 | 0.683 | 0.382 | 4.38x | 8% |
| 16 | 12.1% | 0.970 | 0.680 | 0.696 | 2.40x | 10% |
| 32 | 24.2% | 0.990 | 0.680 | 1.442 | 1.16x | 40% |
| 64 | 48.5% | 0.998 | 0.680 | 2.850 | 0.59x | 8% |

`pass spread` = (slowest - fastest pass) / median pass; above about 50% the latency in that row is unreliable.

## Hand-written text queries (real model, K=5, nprobe=8)

Mean on-topic fraction: IVF 0.957, exact 0.943; mean overlap of IVF with exact 0.971. Median per query: embedding 4.6 ms, IVF search 0.49 ms, exact search 1.77 ms (medians, because a few queries are slow outliers).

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
