> **STATUS: Historical results; numbers predate the T/Vdd-dependent noise model and will be regenerated.**

# ISVLSI Paper Experiments & Performance Comparison (`pypuf_TandV` vs `pypuf-temp`)
## Environment & Caveats
- **Python**: `/home/Harjas/pypuf_TandV/.venv/bin/python` (`numpy 2.5.5`, `scipy 1.18.1`, `matplotlib 3.11.2`).
- **Missing ML dependencies in `.venv`**: `tensorflow` and `scikit-learn` (`sklearn`) are **not installed** in `.venv`, so `pypuf.attack` (`MLPAttack2021`, `LRAttack2021`, `LMNAttack`, `LeastSquaresRegression`) could not be imported. To still provide quantitative modeling-attack comparisons, we ran a NumPy/SciPy L2-regularized Logistic Regression (L-BFGS-B on $\Phi(c)$) and Ridge Least-Squares attack.
- **`total_influence` on `n=64`**: Skipped as requested (exhaustive `n=64` Fourier influence times out).

## 1. Performance / Runtime Benchmark (`N=100,000` CRPs, `n=64`)
| PUF Architecture | Vanilla (ms) | `isvlsi2026` (ms) | `ptm_65nm_lp` (ms) | `pypuf-temp` (ms) | `ptm_65nm_lp` vs `pypuf-temp` |
|---|---:|---:|---:|---:|---:|
| `ArbiterPUF` | 76.97 | 82.36 | 67.27 | 82.26 | 1.22x |
| `XORArbiterPUF` | 150.52 | 157.79 | 142.53 | 148.63 | 1.04x |
| `FeedForwardArbiterPUF` | 313.65 | 301.47 | 279.12 | 302.48 | 1.08x |
| `XORFeedForwardArbiterPUF` | 892.79 | 855.64 | 827.08 | 967.93 | 1.17x |
| `LightweightSecurePUF` | 304.44 | 279.86 | 268.97 | 316.94 | 1.18x |
| `RandomTransformationPUF` | 15870.59 | 17511.55 | 15417.11 | 15593.44 | 1.01x |
| `PermutationPUF` | 416.88 | 397.00 | 367.46 | 501.94 | 1.37x |
| `InterposePUF` | 262.94 | 247.07 | 223.79 | 209.75 | 0.94x |
| `BistableRingPUF` | 17.23 | 13.28 | 11.70 | nan | nanx |
| `XORBistableRingPUF` | 89.83 | 59.43 | 65.79 | nan | nanx |

## 2. Structural Metrics (`N=100,000`, Nominal Operating Point)
| PUF Architecture | `isvlsi2026` `|bias|` | `isvlsi2026` Uniq | `isvlsi2026` Sim | `ptm_65nm_lp` `|bias|` | `ptm_65nm_lp` Uniq | `ptm_65nm_lp` Sim |
|---|---:|---:|---:|---:|---:|---:|
| `ArbiterPUF` | 0.0096 | 0.9353 | 0.4977 | 0.0096 | 0.9353 | 0.4977 |
| `XORArbiterPUF` | 0.0045 | 0.9969 | 0.5017 | 0.0045 | 0.9969 | 0.5017 |
| `FeedForwardArbiterPUF` | 0.0026 | 0.9546 | 0.5124 | 0.0026 | 0.9546 | 0.5124 |
| `XORFeedForwardArbiterPUF` | 0.0004 | 0.9950 | 0.4966 | 0.0004 | 0.9950 | 0.4966 |
| `LightweightSecurePUF` | 0.0076 | 0.9956 | 0.4957 | 0.0076 | 0.9956 | 0.4957 |
| `RandomTransformationPUF` | 0.0074 | 0.9917 | 0.4940 | 0.0074 | 0.9917 | 0.4940 |
| `PermutationPUF` | 0.0035 | 0.9963 | 0.5011 | 0.0035 | 0.9963 | 0.5011 |
| `InterposePUF` | 0.0170 | 0.9962 | 0.5007 | 0.0170 | 0.9962 | 0.5007 |
| `BistableRingPUF` | 0.0206 | 0.9420 | 0.5619 | 0.0206 | 0.9420 | 0.5619 |
| `XORBistableRingPUF` | 0.0022 | 0.9977 | 0.4996 | 0.0022 | 0.9977 | 0.4996 |

## 3. LRR Comparison vs `pypuf-temp/USE_CASE/multi_constant_reliability_analysis.csv` (`isvlsi2026`)
Representative slices (`Vdd=1.5` Temperature Sweep and `T=40` Voltage Sweep):

| PUF Architecture | Sweep | Const | New Median | Baseline Median | $\Delta$ Median | New Slope | Baseline Slope |
|---|---|---|---:|---:|---:|---:|---:|
| `ArbiterPUF` | Temperature Sweep | `Vdd=1.5` | 0.9744 | 0.9744 | +0.0000 | 0.000118 | 0.000118 |
| `ArbiterPUF` | Voltage Sweep | `T=40` | 0.9668 | 0.9668 | +0.0000 | -0.021773 | -0.021773 |
| `XORArbiterPUF` | Temperature Sweep | `Vdd=1.5` | 0.9105 | 0.9105 | +0.0000 | 0.000373 | 0.000373 |
| `XORArbiterPUF` | Voltage Sweep | `T=40` | 0.8865 | 0.8865 | +0.0000 | -0.065275 | -0.065275 |
| `XORBistableRingPUF` | Temperature Sweep | `Vdd=1.5` | 1.0000 | N/A | N/A | -0.000000 | N/A |
| `XORBistableRingPUF` | Voltage Sweep | `T=40` | 1.0000 | N/A | N/A | 0.000000 | N/A |
| `FeedForwardArbiterPUF` | Temperature Sweep | `Vdd=1.5` | 0.9537 | 0.9537 | +0.0000 | 0.000226 | 0.000226 |
| `FeedForwardArbiterPUF` | Voltage Sweep | `T=40` | 0.9394 | 0.9394 | +0.0000 | -0.039184 | -0.039184 |
| `XORFeedForwardArbiterPUF` | Temperature Sweep | `Vdd=1.5` | 0.9305 | 0.9305 | +0.0000 | 0.000316 | 0.000316 |
| `XORFeedForwardArbiterPUF` | Voltage Sweep | `T=40` | 0.9098 | 0.9098 | +0.0000 | -0.059208 | -0.059208 |
| `LightweightSecurePUF` | Temperature Sweep | `Vdd=1.5` | 0.9098 | 0.9098 | +0.0000 | 0.000374 | 0.000374 |
| `LightweightSecurePUF` | Voltage Sweep | `T=40` | 0.8858 | 0.8858 | +0.0000 | -0.065753 | -0.065753 |
| `PermutationPUF` | Temperature Sweep | `Vdd=1.5` | 0.9090 | 0.9090 | +0.0000 | 0.000382 | 0.000382 |
| `PermutationPUF` | Voltage Sweep | `T=40` | 0.8850 | 0.8850 | +0.0000 | -0.066214 | -0.066214 |
| `InterposePUF` | Temperature Sweep | `Vdd=1.5` | 0.8917 | 0.8917 | +0.0000 | 0.000436 | 0.000436 |
| `InterposePUF` | Voltage Sweep | `T=40` | 0.8647 | 0.8647 | +0.0000 | -0.073965 | -0.073965 |

## 4. PTM Node GRR (Deterministic) & LRR (`noisiness=0.05`) Summary
| Node | PUF Architecture | GRR Min (T) | GRR Slope (T, /°C) | GRR Min (V) | GRR Slope (V, /V) | LRR Med (T) | LRR Med (V) |
|---|---|---:|---:|---:|---:|---:|---:|
| `ptm_180nm_bulk` | `ArbiterPUF` | 1.0000 | -0.000000 | 1.0000 | -0.0000 | 0.9840 | 0.9822 |
| `ptm_180nm_bulk` | `XORArbiterPUF` | 0.9883 | -0.000072 | 0.9866 | +0.0026 | 0.9408 | 0.9326 |
| `ptm_180nm_bulk` | `FeedForwardArbiterPUF` | 1.0000 | -0.000000 | 1.0000 | +0.0000 | 0.9733 | 0.9691 |
| `ptm_180nm_bulk` | `XORFeedForwardArbiterPUF` | 1.0000 | -0.000000 | 1.0000 | +0.0000 | 0.9559 | 0.9503 |
| `ptm_180nm_bulk` | `LightweightSecurePUF` | 0.9878 | -0.000076 | 0.9866 | +0.0026 | 0.9410 | 0.9333 |
| `ptm_180nm_bulk` | `RandomTransformationPUF` | 0.9884 | -0.000073 | 0.9868 | +0.0029 | 0.9397 | 0.9327 |
| `ptm_180nm_bulk` | `PermutationPUF` | 0.9873 | -0.000082 | 0.9857 | +0.0053 | 0.9424 | 0.9355 |
| `ptm_180nm_bulk` | `InterposePUF` | 0.9798 | -0.000125 | 0.9778 | +0.0047 | 0.9300 | 0.9209 |
| `ptm_180nm_bulk` | `BistableRingPUF` | 0.9969 | -0.000021 | 0.9965 | +0.0012 | 1.0000 | 1.0000 |
| `ptm_180nm_bulk` | `XORBistableRingPUF` | 0.9877 | -0.000080 | 0.9857 | +0.0033 | 1.0000 | 1.0000 |
| `ptm_65nm_lp` | `ArbiterPUF` | 1.0000 | +0.000000 | 1.0000 | -0.0001 | 0.9862 | 0.9822 |
| `ptm_65nm_lp` | `XORArbiterPUF` | 0.9788 | -0.000126 | 0.9824 | +0.0047 | 0.9483 | 0.9326 |
| `ptm_65nm_lp` | `FeedForwardArbiterPUF` | 1.0000 | -0.000000 | 1.0000 | +0.0000 | 0.9771 | 0.9691 |
| `ptm_65nm_lp` | `XORFeedForwardArbiterPUF` | 1.0000 | -0.000000 | 1.0000 | +0.0000 | 0.9619 | 0.9503 |
| `ptm_65nm_lp` | `LightweightSecurePUF` | 0.9776 | -0.000133 | 0.9813 | +0.0064 | 0.9487 | 0.9333 |
| `ptm_65nm_lp` | `RandomTransformationPUF` | 0.9806 | -0.000120 | 0.9832 | +0.0046 | 0.9473 | 0.9327 |
| `ptm_65nm_lp` | `PermutationPUF` | 0.9786 | -0.000136 | 0.9816 | +0.0093 | 0.9494 | 0.9355 |
| `ptm_65nm_lp` | `InterposePUF` | 0.9659 | -0.000204 | 0.9708 | +0.0076 | 0.9383 | 0.9209 |
| `ptm_65nm_lp` | `BistableRingPUF` | 0.9946 | -0.000034 | 0.9954 | +0.0025 | 1.0000 | 1.0000 |
| `ptm_65nm_lp` | `XORBistableRingPUF` | 0.9774 | -0.000140 | 0.9810 | +0.0063 | 1.0000 | 1.0000 |
| `ptm_16nm_hp` | `ArbiterPUF` | 1.0000 | +0.000000 | 0.9998 | -0.0006 | 0.9868 | 0.9822 |
| `ptm_16nm_hp` | `XORArbiterPUF` | 0.9768 | -0.000135 | 0.9650 | -0.0477 | 0.9502 | 0.9326 |
| `ptm_16nm_hp` | `FeedForwardArbiterPUF` | 1.0000 | -0.000000 | 1.0000 | -0.0000 | 0.9781 | 0.9691 |
| `ptm_16nm_hp` | `XORFeedForwardArbiterPUF` | 1.0000 | -0.000000 | 1.0000 | -0.0000 | 0.9634 | 0.9503 |
| `ptm_16nm_hp` | `LightweightSecurePUF` | 0.9754 | -0.000147 | 0.9638 | -0.0481 | 0.9508 | 0.9333 |
| `ptm_16nm_hp` | `RandomTransformationPUF` | 0.9784 | -0.000124 | 0.9648 | -0.0533 | 0.9498 | 0.9327 |
| `ptm_16nm_hp` | `PermutationPUF` | 0.9765 | -0.000147 | 0.9667 | -0.0391 | 0.9515 | 0.9355 |
| `ptm_16nm_hp` | `InterposePUF` | 0.9623 | -0.000221 | 0.9445 | -0.0747 | 0.9408 | 0.9209 |
| `ptm_16nm_hp` | `BistableRingPUF` | 0.9941 | -0.000037 | 0.9922 | -0.0082 | 1.0000 | 1.0000 |
| `ptm_16nm_hp` | `XORBistableRingPUF` | 0.9750 | -0.000150 | 0.9631 | -0.0498 | 1.0000 | 1.0000 |

## 5. ML Modeling Attacks
- Skipped in this run as requested (`tensorflow` and `scikit-learn` are also not installed in `.venv`, so `pypuf.attack` cannot be imported).
> Historical comparison results include the retired `isvlsi2026` preset; current model behavior is documented in [MODEL.md](MODEL.md).

