# Why rallies are missed or mislabelled (all five sets, scoresheet as truth)

Sheet: 225 points (44, 50, 50, 47, 34). Declared rallies: 182 after the rule change below (177 before).
Alignment of rallies to sheet points is by server, winner and clock, so single attributions can be off by a point.

## How a rally is declared
1. Candidates: direction changes of the ball track (about 2000 per set, 90% not touches).
2. The classifier keeps a candidate as a touch if P(touch) >= 0.5 (after prior correction).
3. Kept touches further apart than 4 s start a new group.
4. A group is a rally if it opens with a serve or a reception (new: or with a dig and at least 3 touches). The rally ends at its
   last kept touch, not when the ball is dead. Its winner is the team that serves the next rally.

## Too few (about 51 of 225 sheet points have no rally)
- Missing points sit in stretches where play is going on but the classifier calls every candidate "no touch", usually with 0.98+
  confidence (set 1, 2:03-2:46: 83 candidates, 1 kept). Those stretches are 20 to 140 s long.
- Groups dropped for not opening with serve/reception: set 1 two, set 2 ten, set 3 ten (sets 4 and 5 none). Some were real
  rallies (16 and 14 touches) whose serve was missed. Dig-opened groups with 3+ touches are now kept (+5 rallies).
- Rallies end too early: declared rallies last about 2 s and have 4 touches on average (real rallies are longer), because touches
  in the middle of a rally are missed. The count is unaffected, clip windows are.

## Too many (only about 8 of 177)
- Extras are mostly rallies with repeated serve touches (the toss, the hit and a bounce are separate candidates, 1.6 serve
  touches per rally on average) in dead time between points. Rare.

## Which points go wrong (sheet truth, near team A = DUWO08, far team B)
| Point type | Points | Match | Wrong server/winner | No rally |
|---|---|---|---|---|
| A serves and wins (holds) | 50 | 41 | 7 | 2 |
| A serves, B wins (A loses serve) | 66 | 33 | 17 | 16 |
| B serves, A wins (side-out for A) | 66 | 31 | 25 | 10 |
| B serves and wins (holds) | 43 | 9 | 11 | 23 |
- Near-team serving is detected well when the near team keeps scoring (82%) and poorly otherwise.
- Far-team serving points: only 40 of 109 match. When B holds serve, 23 of 43 points have no rally at all: two or more
  consecutive far serves are nearly invisible.
- Most wrong-server cases are B serves and A wins: the rally is declared as served by A, because the far serve is not seen and a
  near-team touch is read as the serve.
- Winner errors follow server errors (winner = next rally's server), so a missed far serve also flips the previous rally.

## Tried and not good enough
Decoding one serve per sheet point (server known from the sheet, serve probability and team from the model): 20 anchors checked
per set, the chosen time agrees with the existing rally start within 3 s for 13/20, 4/17, 11/17, 12/19, 5/12. Not used.

## Next steps
1. Recall of touches in rallies (mid-rally touches), then far-side serve detection (toss and ball far away).
2. Re-derive rally boundaries from serve evidence plus the sheet's server sequence once far serves are detectable.


## Update: touch recall (this round)
Cause: the prior correction (EM re-weighting to the candidates' own mix) pushed nearly every candidate to "no touch": only 19% of
held-out hand-labelled touches were kept. Without it 93% are kept but 34% of hand-labelled non-touches too.
Changes (all in `settings.py`, offline sweeps over the five sets against the sheet):
1. `action_prior_strength` 0.25 (partial correction; 0 = as trained, 1 = full). Best compromise (recall 71%, false touches 25% on the hard labelled sample).
2. `action_rally_gap_s` 3.5 (touch groups split at 3.5 s instead of 4; 3 s finds more rallies but also more extras).
3. `action_serve_thr` 0.4 (a candidate with P(serve) >= 0.4 is kept even if P(touch) is low).
4. Hysteresis (`action_touch_lo`) and a global shift of the team probability were tried and did not help.
Result against the sheet (raw detection, before applying the sheet): rallies 220 of 225 points; exact matches 160 (was 108),
no rally 20 (was 49-51), not on the sheet 15 (was 6-8), wrong server or winner 45 (was 61-68).
Remaining: far-team serves read as the near team's (24% of far serves), and consecutive far serves (hold) are still the weakest.
Colour of the shirt around the ball (white vs red/green) was tried as a team cue from the contact-sheet crops: no better than chance.
