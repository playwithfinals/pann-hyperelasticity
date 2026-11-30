# The idea in plain language

No fancy math needed. If you can read `y = 2x`, you can follow this.

## The whole thing in one picture

```
 stretch the rubber -> rotation-proof numbers -> small neural net -> ENERGY stored in the rubber
                                                                         |
                                                       slope of the energy
                                                                         |
                                                                         v
                                                              FORCE (stress) in the rubber
```

The net never guesses the force directly. It guesses the **energy**, and the force is the **slope** of that energy. That one choice gives us a lot of physics for free.

## 1. Energy and force (spring warm-up)

A spring has stored energy `W = 1/2 * k * x^2`. Here `k` is how stiff it is and `x` is how far you stretch it.

1. Pick `k = 2` and stretch `x = 3`.
2. Energy: `W = 1/2 * 2 * 3^2 = 9`.
3. Force is the slope of the energy: `k * x = 2 * 3 = 6`.

Rubber is a fancier spring. Our net learns its energy, and we get the force by taking the slope.

## 2. Why energy first?

Think of a hilly track. Energy is your height. Force is how steep the track is. If force always comes from a height, then walking a loop and coming back gives you zero free energy. A net that outputs force directly could cheat and make energy out of nothing. Ours can't.

The computer finds slopes for us. That is called **autograd**.

## 3. Rotation shouldn't matter

Rubber doesn't care which way you hold it. So we only feed the net numbers that don't change when you spin the sample.

Small example: the arrow `(3, 4)` has length `sqrt(9 + 16) = 5`. Spin it 90 degrees to `(-4, 3)`. The length is `sqrt(16 + 9) = 5`. Same number. The paper uses a few numbers like that, called **invariants** (`I1, I2, I3, -2J`).

## 4. The bowl rule (convexity)

A bowl shape is stable: drop a marble in and it settles. Energies that aren't bowl-shaped make unstable simulations. So we force the net's energy to be a bowl.

The building block is `softplus(x) = log(1 + e^x)`, a smooth ramp. To check for a bowl, pick two points and look at the middle. A bowl sits below the straight line between them.

1. `softplus(-2) = 0.127` and `softplus(2) = 2.127`.
2. Average of the two: `(0.127 + 2.127) / 2 = 1.127`.
3. The middle point: `softplus(0) = 0.693`.
4. `0.693` is less than `1.127`, so the curve dips below the line. It's a bowl.

Now the rule: bowls added together with positive weights are still a bowl. A negative weight flips it:

* `-softplus(0) = -0.693`, and the line average is `-1.127`. Now `-0.693` is above the line. That's an upside-down bowl, not what we want.

So every weight in the net has to be 0 or more. In the code that's `softplus(raw_weight)`, which is never negative.

## 5. Two fixes

**Fix A: at rest, nothing happens** (normalization). Rubber that isn't stretched must have zero energy and zero force.

1. Say the raw net gives energy `0.7` at rest. Subtract `0.7`, and the energy at rest is `0`.
2. Say the raw net's slope at rest is `0.2`, so the rubber would push on itself for no reason. Add a helper term whose slope is `-0.2`.
3. Total slope: `0.2 - 0.2 = 0`. The force at rest is exactly zero for any weights, even untrained ones. There's a test for this in `tests/`.

**Fix B: can't squash to nothing** (growth). Real rubber can't be crushed to zero volume. We add `(J + 1/J - 2)^2`, where `J` is the volume ratio.

1. Nothing changes: `J = 1` gives `(1 + 1 - 2)^2 = 0`.
2. Crushed to 10%: `J = 0.1` gives `(0.1 + 10 - 2)^2 = 8.1^2 = 65.61`. Big penalty.
3. Blown up 10 times: `J = 10` gives `(10 + 0.1 - 2)^2 = 65.61`. Also a big penalty.

## 6. The experiment

* **Train** on 15 points where the rubber is only pulled a little (stretch 0.8 to 1.1, so squeezed 20% to pulled 10%).
* **Test** on things it never saw: pulled up to 4 times, pulled in two directions at once (biaxial), and sheared (like sliding the top of a deck of cards sideways).
* **Compare** 3 models: a plain net with no physics, a net that predicts energy but has no extra rules, and ours (the PANN).

What happened:

```
Shear test, runs with error below 1:   Basic net  0 / 30     PANN  21 / 30     (physics wins)
Long pull and two-way pull:            PANN is about 3x better than the Basic net (median),
                                       but the paper's best numbers only show up in some runs
```

## 7. Mini dictionary

| word | meaning |
|---|---|
| stretch | new length divided by old length (1.5 means pulled to 150%) |
| energy | energy stored in the rubber, per bit of volume |
| stress | the push-back force, per bit of area |
| invariant | a number that doesn't change when you rotate the sample |
| convex | bowl-shaped, no sneaky dips |
| softplus | a smooth ramp, `log(1 + e^x)`, and a bowl by itself |
| autograd | the computer finding slopes for you |
| extrapolation | predicting outside the range you trained on |
| polyconvex | the grown-up version of "bowl" that rubber physics needs |

## 8. Things to try

Change one thing, then run `python reproduce.py --restarts 5` or `pytest -q`:

1. In `pann/models.py` change `H = 4` to `H = 8`. Do more neurons help on the pull tests?
2. In `psi_pann`, delete the `+ growth(J)` line. Which test fails?
3. Run `python reproduce.py --method SLSQP` and compare the tables. (The medians came out about the same. Why might that be?)
