# PANN from scratch

My first try at reproducing a research paper. A neural network learns how rubber stretches, and the physics rules are built into it, so it can't break them, even on stretches it never saw in training.

Paper: L. Linden, D. K. Klein, K. A. Kalina, J. Brummund, O. Weeger, M. Kästner,
*Neural networks meet hyperelasticity: A guide to enforcing physics*,
J. Mech. Phys. Solids 179 (2023) 105363.
[arXiv:2302.02403](https://arxiv.org/abs/2302.02403) · [doi:10.1016/j.jmps.2023.105363](https://doi.org/10.1016/j.jmps.2023.105363)

This is not the authors' code (the paper doesn't link any). It is written from the paper's equations, in about 150 lines of JAX. It covers the paper's isotropic model and its Section 4.1.2 experiment.

**New here?** Read [docs/EXPLAINER.md](docs/EXPLAINER.md) first. Same ideas in plain language, with small number examples.

![results](results/pann_results.png)

Top row: stress. Bottom row: stored energy. Thick lines are the runs with the lowest training loss, thin lines are all 30 runs.

## The idea

```
stretch F -> C = F^T F -> rotation-proof numbers -> convex neural net -> ENERGY -> slope of energy = STRESS
                          (I1, I2, I3, -2J)         (weights >= 0)        |
                                                                          + growth term + normalization terms
```

* The network predicts the **energy**, not the force. Stress is the slope of the energy (autograd does that), so energy is conserved.
* It only sees numbers that don't change when you rotate the sample, so rotation can't change the answer.
* All weights are **>= 0** and the activation is `softplus`, which makes the energy bowl-shaped (convex). That keeps simulations stable.
* Two extra terms: a **growth term** (energy goes to infinity if volume goes to 0 or infinity) and **normalization terms** (zero energy and zero stress when nothing is stretched).

## What I ran

Train on 15 points of a tiny uniaxial test (stretch 0.8 to 1.1). Then test on things the models never saw: pulling up to 4x, pulling in two directions at once (biaxial), and simple shear. Three models, each with 4 neurons, 30 random restarts each:

* **LV**: a plain network, no physics
* **Basic**: a network that predicts energy, but with none of the extra rules
* **PANN**: the full model from the paper

The true material is Neo-Hooke rubber (E = 1 MPa, nu = 0.3, same as the paper).

## Results

Stress error (MSE in kPa², lower is better). Each number is the median over 30 runs.

| test | LV | Basic | **PANN** | paper's PANN |
|---|---:|---:|---:|---:|
| training data | 5.9e-2 | 9.4e-6 | 1.7e-4 | 3.9e-5 |
| pull up to 4x | 3.1e4 | 2.0e5 | 6.5e4 | 6.2e2 |
| biaxial | 1.2e6 | 1.4e6 | 4.3e5 | 4.1e3 |
| **simple shear** | 1.6e6 | 8.8e4 | **4.4e-4** | 1.6e-5 |

The exact output is in [results/results.txt](results/results.txt).

## What worked

* **Shear.** The PANN gets shear almost perfectly: error below 1 kPa² in 21 of 30 runs. The Basic network never does (0 of 30).
* **Rest state.** In all 30 PANNs, energy and stress at no stretch are zero (about 1e-16).
* **Never negative energy.** No negative energy showed up in 22,000 sampled stretches.
* **Offset test** (paper Fig. 3b). Trained on data shifted by +100 kPa, the Basic network still predicts 34 kPa of stress at no stretch. The PANN predicts exactly 0.

## What didn't

* **The pull tests.** The paper reports about 6e2 and 4e3. Our median PANN is only about 3x better than the Basic network, not 100x. Some single runs get close to the paper's numbers, but most don't.
* **"Best of 30" is shaky.** Lots of runs fit the 15 training points almost perfectly and still behave differently outside them. The run with the lowest training loss (the thick line in the figure) turned out to be a bad one, and tiny changes in floating point numbers changed which run won. So the table uses medians and the figure shows all the runs. I didn't pick any model by looking at the test results.
* **Optimizer.** The paper used SLSQP and I first used L-BFGS-B. I tried both (`--method SLSQP`) and the medians came out about the same (PANN: pull 4.5e4, biaxial 3.2e5, shear below 1 in 20 of 30 runs). So that is not why the numbers differ. I don't know what is. Maybe the exact training points or the starting weights.
* **LV looks good on one test.** On the long pull it beats the PANN median, because that is the same kind of stretch as its training data. It falls apart on shear and biaxial.

## Small differences from the paper

* Weights stay >= 0 using `softplus(raw)` instead of a hard constraint.
* Units are MPa inside the code.
* Our 15 training stretches are `linspace(0.8, 1, 8)` plus `linspace(1, 1.1, 8)` without the repeated 1.0.
* Not done: the transversely isotropic model, the 300-run statistics (Sec. 4.2), the finite element torsion example (Sec. 4.3), and the non-negativity proof (App. C).

## Run it

```bash
pip install -r requirements.txt
pytest -q                           # 15 tests, about 30 seconds
python reproduce.py --restarts 5    # quick look, about 1 minute
python reproduce.py                 # full run, about 5 minutes on 1 CPU
python reproduce.py --method SLSQP  # try the paper's optimizer
```

## What the tests check

Each test is one claim from the paper, checked with numbers:

* Neo-Hooke stress really is the slope of its energy.
* The PANN is zero at rest for any weights, even untrained ones. The Basic network is not.
* Rotating the sample doesn't change the energy, and stress stays symmetric.
* The energy is polyconvex (checked on random points).
* Energy blows up for crushed or blown-up volumes (with the network switched off, so only the growth term is left).
* A full training run works.

I also broke the model on purpose (removed the normalization term, allowed negative weights, removed the growth term) and made sure each one makes a test fail.

## Files

```
pann/materials.py   the true Neo-Hooke rubber + uniaxial / biaxial / shear tests
pann/models.py      invariants, convex network, growth + normalization, the 3 models
pann/train.py       loss (paper Eq. 57), random restarts, error metric
reproduce.py        runs the experiment, writes the figure and results.txt
tests/              the tests (they run on every push, see .github/workflows)
pytest.ini          tells pytest where to find the code
docs/EXPLAINER.md   the whole idea in plain language
```

## License and credit

Code is MIT (see `LICENSE`). The paper belongs to its authors and is not copied here. If you use these ideas, cite the paper above.
