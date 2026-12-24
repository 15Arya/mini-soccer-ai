Average over 4 separately trained models; each pair plays both ends. Matches last 2 minutes.

| Match | Played | Goals for | Goals against | Won | Drew | Lost | Goal difference | Shots | Passes completed |
|---|---|---|---|---|---|---|---|---|---|
| learned (round 0) v rules | 800 | 1.91 | 0.12 | 84% | 15% | 1% | +1.79 ± 0.04 | 39 | 10% |
| learned (round 1) v rules | 800 | 0.79 | 0.08 | 49% | 49% | 3% | +0.71 ± 0.03 | 23 | 8% |
| learned (round 2) v rules | 800 | 2.22 | 0.13 | 94% | 6% | 0% | +2.09 ± 0.04 | 41 | 52% |
| learned (round 3) v rules | 800 | 2.56 | 0.12 | 98% | 2% | 0% | +2.44 ± 0.04 | 46 | 77% |
| search v rules | 80 | 2.64 | 0.10 | 99% | 1% | 0% | +2.54 ± 0.13 | 47 | 81% |
| search v learned | 320 | 0.45 | 0.23 | 31% | 55% | 14% | +0.22 ± 0.05 | 36 | 80% |

± is one standard error. Round 0 learned only from the hand-written players.

| Model | Actions checked | Really worked | Average gap between predicted and real rate |
|---|---|---|---|
| shot | 19,526 | 5.8% | 0.7% |
| pass | 28,020 | 44.5% | 1.3% |
| dribble | 13,448 | 85.9% | 2.0% |
