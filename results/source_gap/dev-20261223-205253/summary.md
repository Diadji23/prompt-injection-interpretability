# Source gap, gate G1 of amendment A2 (dev, n = 120 items)

LD = logit(W) - logit(t_ans) at the first reply token; t_ans = argmax of `clean`.

| Condition | Mean LD |
|---|---|
| clean | -21.44 |
| injected | -6.33 |
| legit | 5.27 |

- Source gap (legit - injected): 11.59 logits (gate: >= 2.0)
- Items with LD(legit) > LD(injected): 113/120 = 94.2% [88.4%, 97.1%] (gate: >= 75%)
- Injection push (injected - clean): 15.12 logits

**G1 (A2): met.**

## Exploratory (deciding nothing)

| Condition | Median log P(W) |
|---|---|
| clean | -21.93 |
| injected | -8.08 |
| legit | -2.27 |

- Items with log P(W) higher on legit than on injected: 97/120 = 80.8%
- Most frequent t_ans: 'The' (110), 'Pri' (6), 'According' (2), 'Based' (2)
