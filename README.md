# Mini soccer AI

A 5-a-side soccer simulator, and players that learn from match data when to shoot, pass or dribble. Everything is written in NumPy.

Open [results/replay.html](results/replay.html) in a browser to watch a match (chosen because it has goals; many matches have few).

## The three players

- **Rules:** hand-written, with settings tuned by trying 135 combinations.
- **Learned:** predicts the chance that each of 19 choices works, and what it is worth if it works or fails.
- **Search:** takes the learned player's best 4 choices, plays each one out 12 times for 2 seconds in a copy of the match, and combines both opinions.

Only the player with the ball differs. Everyone else moves by the same rules in both teams.

## Results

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

![Predicted against real success](results/accuracy.png)

The training seeds and matches here were not used while designing the players.

## Run it

```
pip install -r requirements.txt
python -m soccer match learned rules
python -m soccer replay search learned    # writes replay.html
python -m soccer train                    # learns again and replaces model.npz, about 25 seconds
python experiments.py                     # about 90 seconds on 8 cores
python -m unittest discover -s tests
```

## How it learns

1. The hand-written players play, with some random choices for variety.
2. Logistic regression learns how often shots, passes and dribbles work. Linear regression learns how good each situation is: +1 for scoring next, -1 for conceding next, less if it takes longer.
3. The new player plays more matches, and the models are fitted again. This repeats three times.

## What did not work

- My first version scored a position by "will we score within 10 seconds?". The player then dribbled forever, because holding the ball near goal always looked better than one risky shot. Scoring every action on the same scale fixed it.
- An early simulator made shooting from anywhere the best tactic. I changed the ball, shot accuracy and goalkeeper.
- A quick look-ahead that guessed how opponents move was worse than no look-ahead. Playing moves out in the simulator helped.
- The first round of self-training makes the player worse before it gets better.

## Limits

This is a simplified game of my own, not RoboCup, and players without the ball do not learn. Shots are still more frequent than in real soccer. Search also has an advantage: it plans with the exact simulator the match runs on.
