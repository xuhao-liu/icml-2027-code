# Code, rules and outputs
Python 3.11 or later with numpy, scipy and matplotlib. `ioh` is needed only to rerun the black-box test, `scikit-learn` only for the design runs, and `torch`, `diffusers` and `transformers` only for the diffusion gate.

| Path | Content |
|---|---|
| `law_example.py` | the forecast (Algorithm 1), self-contained, with a check by simulation |
| `math/` | controlled problems: rule, hashes, code, outputs `t*.csv`, scoring |
| `math_v4/` | finer integration grid, recomputed truths, numerical checks of the proof |
| `math_m6/` | supplementary controlled test M6 (five alignments share one proposal): rule, hashes, code, outputs, scoring |
| `inverse/` | linear inverse problems: rule, hashes, code, outputs `test_*.csv`, scoring |
| `bbob/` | black-box functions: rule, hashes, code, outputs `T*.csv`, scoring |
| `diffusion/` | the gate that failed: rule, hashes, code, result |
| `posthoc/` | analysis made after the tests, see the list below |
| `paper/` | figures |

| In `posthoc/` | Used for |
|---|---|
| `censor*.py` | settings of the inverse test that never reached their target |
| `qg*.py` | two further forecasts: quality gain and three moments |
| `integer.py`, `integer_all.py` | every rule scored with the integer count |
| `sp.py`, `exactF.py` | variants of the formula, small counts, exact tail probability |
| `valid.py`, `valid_sum.py` | integral references for 396 inverse settings (outputs `v/v_*.npy`) |
| `leading.py`, `leading_inv.py`, `lead_sum.py` | leading error term (outputs `v/lead_*.npy`) |
| `bbob_fit.py`, `bbob_sum.py` | black-box error by source and group (outputs `b/`) |
| `bbob_ref.py`, `ref_sum.py` | second, independent black-box reference; three moments on the same fits (outputs `r/`) |

The rule files (`PROTOCOL.md`, `GATE.md`) are the originals, byte for byte, so that the hashes match. They are not in English. Appendices B and E of the paper translate them. The early runs of Appendix F (small network, language model) had no fixed rules, and their code is not included.

Check hashes and outcomes without rerunning anything (seconds):

    for d in math math_m6 inverse bbob; do (cd $d; grep -v 2026 HASHES.txt | sha256sum -c); done
    (cd math; python verdict.py); python math_m6/verdict6.py; (cd inverse; python verdict.py test); (cd bbob; python verdict.py)
    python posthoc/censor_sum.py; python posthoc/integer.py; python posthoc/sp.py; python posthoc/bbob_sum.py; python posthoc/integer_all.py; python posthoc/valid_sum.py; python posthoc/lead_sum.py; python posthoc/ref_sum.py; python paper/figs.py; python paper/fig_scale.py

`inverse/data/images.npz` is not included because of its size, so its line fails in the check above. `inverse/prep.py` builds it from Fashion-MNIST, CIFAR-10 (python version) and OrganAMNIST (28 pixels) placed in `inverse/data/`. The file names are in the script.

Rerun a test: `python math/sweep.py 20261229 PART 5 out.csv test` for PART 0-4, `python inverse/run.py test PART 6` for PART 0-5, `python bbob/run3.py PART 5 DIM INST0 NINST out.csv` with (5, 11, 2), (10, 11, 2) and (20, 11, 1), `python math_m6/run6.py PART 6` for PART 0-5. Set `OMP_NUM_THREADS=1` and run parts in parallel.
