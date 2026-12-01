# Physics-Augmented Neural Network for Rubber

[![tests](https://github.com/playwithfinals/pann-hyperelasticity/actions/workflows/ci.yml/badge.svg)](https://github.com/playwithfinals/pann-hyperelasticity/actions)

A neural network that predicts how rubber pushes back when you stretch it, with the rules of physics built into the network itself. 
This project re-implements the model from a 2023 research paper in about 150 lines of Python (JAX) and repeats one of the paper's experiments.

Paper: L. Linden, D. K. Klein, K. A. Kalina, J. Brummund, O. Weeger, M. Kästner, [*Neural networks meet hyperelasticity: A guide to enforcing physics*](https://arxiv.org/abs/2302.02403), Journal of the Mechanics and Physics of Solids 179 (2023), [doi:10.1016/j.jmps.2023.105363](https://doi.org/10.1016/j.jmps.2023.105363).

The paper does not come with code, so this code was written from its equations. It covers the paper's main model (rubber that behaves the same in every direction) and its Section 4.1.2 experiment.

New to the topic? Start with the [simple explainer](docs/EXPLAINER.md).

![Results](results/pann_results.png)

Top row is the stress. Bottom row is the stored energy. 

Thick lines are the runs with the lowest training loss, thin lines are all 30 runs.

## What the model does

1. You give it a stretch of the rubber.
2. The network predicts the **energy stored** in the rubber.
3. The **stress** (how hard the rubber pushes back) is the slope of that energy, which the computer finds automatically.

Because the network predicts energy first, four rules from the paper hold by design:

- Rotating the sample does not change the answer.
- Energy and stress are exactly zero when nothing is stretched.
- The energy is bowl-shaped, which keeps simulations stable. This is done by keeping every weight at zero or above.
- The energy shoots up if the rubber is crushed or blown up to an extreme volume.

## The experiment

Train on 15 points from a simple one-direction pull (stretch 0.8 to 1.1). Then test on three things the model never saw: pulling up to 4 times the length, pulling in two directions at once, and sliding sideways (shear). The true rubber is the textbook Neo-Hooke model (stiffness E = 1 MPa, Poisson's ratio 0.3, same as the paper).

Three models, each with 4 neurons and 30 random starts:

- **LV**: a plain network with no physics.
- **Basic**: a network that predicts energy but has none of the four rules.
- **PANN**: the full model from the paper.

## Results

Error is the average squared difference from the true stress, in kPa² (lower is better). Each number is the median of 30 runs. 
Full output: [results/results.txt](results/results.txt).

| Test | LV | Basic | PANN | Paper's PANN |
|---|---:|---:|---:|---:|
| Training data | 5.9e-2 | 9.4e-6 | 1.7e-4 | 3.9e-5 |
| Pull up to 4x | 3.1e4 | 2.0e5 | 6.5e4 | 6.2e2 |
| Two-direction pull | 1.2e6 | 1.4e6 | 4.3e5 | 4.1e3 |
| Sideways slide (shear) | 1.6e6 | 8.8e4 | 4.4e-4 | 1.6e-5 |

### What worked

- **Shear.** The PANN gets shear almost exactly right: error under 1 kPa² in 21 of 30 runs. The Basic network never does (0 of 30).
- **Rest state.** In all 30 PANNs, energy and stress with no stretch are zero (about 1e-16).
- **No negative energy.** None showed up in 22,000 sampled stretches.
- **Shifted data.** Trained on data shifted by 100 kPa, the Basic network still predicts 34 kPa of stress at rest. The PANN predicts exactly 0.

### What did not match the paper

- **Pull tests.** The paper reports about 6e2 and 4e3. The median PANN here is only about 3 times better than the Basic network. A few single runs get close to the paper's numbers, most do not.
- **Picking the best run.** Many runs fit the 15 training points almost perfectly and still differ outside them. The run with the lowest training error turned out to be a bad one, and tiny changes in rounding changed which run won. So the table uses medians and the figure shows every run.
- **Optimizer.** The paper used SLSQP and this project first used L-BFGS-B. A separate 30-run test with SLSQP gave about the same medians (PANN: pull 4.5e4, two-direction pull 3.2e5, shear under 1 in 20 of 30 runs), so that is not the cause. The cause is still unknown. It could be the exact training points or the starting weights.
- **LV on the long pull.** LV beats the PANN median there, because the test is the same kind of stretch it trained on. It fails badly on the other two tests.

### Differences from the paper

- Weights are kept at zero or above with `softplus(raw)` instead of a hard limit.
- The code uses MPa internally. Errors are reported in kPa².
- The 15 training stretches are `linspace(0.8, 1, 8)` plus `linspace(1, 1.1, 8)` without the repeated 1.0.
- Not included: the model for materials with a built-in direction, the 300-run statistics (Section 4.2), the finite element example (Section 4.3), and the non-negativity proof (Appendix C).

## Run it

Tested with Python 3.12.

```bash
pip install -r requirements.txt
pytest -q                           # 15 tests, about 30 seconds
python reproduce.py --restarts 5    # quick run, about 1 minute
python reproduce.py                 # full run, about 5 minutes
python reproduce.py --method SLSQP  # use the paper's optimizer
```

## Tests

The 15 tests in [tests/test_pann.py](tests/test_pann.py) run on every push through [GitHub Actions](.github/workflows/ci.yml). Each one checks a claim from the paper with numbers:

- The true rubber's stress is the slope of its energy.
- The PANN has zero energy and zero stress at rest for any weights, even untrained ones. The Basic network does not.
- Rotating the sample does not change the energy, and stress stays symmetric.
- The energy is bowl-shaped in the way the paper requires (checked on random points).
- Energy grows without limit for crushed or blown-up volumes (with the network switched off, so only the growth term is left).
- A full training run works.

The tests were also checked by breaking the model on purpose: removing the rest-state fix, allowing negative weights, and removing the growth term. Each change made a test fail.

## Files

| Path | What it is |
|---|---|
| [pann/materials.py](pann/materials.py) | The true rubber and the three test types |
| [pann/models.py](pann/models.py) | The three models |
| [pann/train.py](pann/train.py) | Training, random starts, error measure |
| [reproduce.py](reproduce.py) | Runs the experiment, writes the figure and numbers |
| [tests/](tests) | The tests |
| [docs/EXPLAINER.md](docs/EXPLAINER.md) | The ideas in plain language |
| [results/](results) | The figure and the output of the full run |
| [requirements.txt](requirements.txt), [pytest.ini](pytest.ini) | Setup files |

## References

- [Paper on arXiv](https://arxiv.org/abs/2302.02403) and [in the journal](https://doi.org/10.1016/j.jmps.2023.105363)
- [JAX](https://github.com/jax-ml/jax) and [SciPy](https://scipy.org), the libraries used
- [Another implementation of the same model](https://bleyerj.github.io/jaxmat/demos/neural_network_models/hyperelastic_PANN.html), for comparison. Not used for this code.

## License

MIT, see [LICENSE](LICENSE). The paper belongs to its authors and is not copied here. If you use these ideas, cite the paper.
