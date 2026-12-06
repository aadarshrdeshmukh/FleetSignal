# Fleet data volume

A reading cycle samples all six metrics once on each server. One wide row contains six scalar readings. The production fleet has 5,000 servers, 200 enterprise customers and a five-minute sampling interval.

| Quantity | Working | Result |
|---|---|---:|
| Scalar readings per fleet cycle | 5,000 × 6 | 30,000 |
| Cycles per server per day | 24 × 60 ÷ 5 | 288 |
| Scalar readings per fleet day | 30,000 × 288 | 8,640,000 |
| Scalar readings per server per day | 6 × 288 | 1,728 |
| Scalar readings per 365-day year | 8,640,000 × 365 | 3,153,600,000 |
| Mean servers per customer | 5,000 ÷ 200 | 25 |

The default classroom sample uses 50 servers over 30 days. That gives 50 × 30 × 288 = 432,000 rows and 2,592,000 scalar readings. These calculations assume continuous sampling. Missing samples and duplicate submissions would change observed counts.

Run `python config.py` to recalculate the production totals.
