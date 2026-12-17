# Control experiments

HV ratio (higher is better) against the exact front or the union of all runs (main and control).

## A. Same preference-guided repair for the baselines (remark 3)

### single-day instances

| Instance | NSGA-II | NSGA-II+PR | NSGA-II+PR+OPS | MOEA/D | MOEA/D+PR | QMEA-K | QMEA-K+PR | MO-ALNS | QMEA-SK |
|---|---|---|---|---|---|---|---|---|---|
| S10 | 0.994- | **1.000=** | **1.000=** | 0.998- | **1.000=** | 0.994- | **1.000=** | 0.995- | **1.000** |
| S15 | 0.999= | 0.999= | 0.999= | **1.000+** | **1.000+** | 0.999= | 0.999= | 0.979- | 0.999 |
| S20 | 0.987- | **1.000=** | **1.000+** | 0.989- | 0.999= | 0.992- | **1.000=** | 0.978- | 0.999 |
| M40 | 0.947= | 0.941= | **0.963=** | 0.948= | 0.947= | 0.936- | 0.935- | 0.938- | 0.952 |
| M60 | 0.891= | 0.906+ | 0.907+ | 0.890= | **0.911+** | 0.883= | 0.880= | 0.878= | 0.882 |
| L80 | 0.887- | 0.938= | **0.941=** | 0.892- | 0.936= | 0.862- | 0.913- | 0.914- | 0.931 |
| G100 | 0.831- | 0.922= | **0.927=** | 0.831- | 0.898= | 0.769- | 0.885- | 0.904= | 0.911 |
| G150 | 0.870- | 0.939- | **0.954=** | 0.875- | 0.927- | 0.814- | 0.923- | 0.916- | 0.952 |
| G200 | 0.839- | 0.955= | 0.956= | 0.859- | 0.941- | 0.784- | 0.917- | 0.919- | **0.958** |

Average Friedman rank (1 = best): NSGA-II+PR+OPS 2.39, NSGA-II+PR 2.83, QMEA-SK 3.61, MOEA/D+PR 3.67, QMEA-K+PR 5.39, MOEA/D 5.67, MO-ALNS 6.78, NSGA-II 6.94, QMEA-K 7.72
Friedman chi2 = 36.57, p = 1.4e-05.
Wilcoxon vs QMEA-SK on the per-instance means (p, Holm-adjusted p): MO-ALNS (0.00391, 0.0312), QMEA-K (0.0195, 0.137), NSGA-II (0.0273, 0.164), MOEA/D (0.0391, 0.195), QMEA-K+PR (0.0391, 0.195), NSGA-II+PR+OPS (0.0781, 0.234), MOEA/D+PR (0.652, 1), NSGA-II+PR (0.844, 1)

### multi-day instances

| Instance | NSGA-II | NSGA-II+PR | NSGA-II+PR+OPS | MOEA/D | MOEA/D+PR | QMEA-K | QMEA-K+PR | MO-ALNS | QMEA-SK |
|---|---|---|---|---|---|---|---|---|---|
| D-S8 | 0.998= | **1.000=** | **1.000=** | 0.995- | 0.999= | 0.998- | 0.996- | 0.999= | **1.000** |
| D-S10 | 0.952- | 0.996= | **0.998+** | 0.964- | 0.995= | 0.966- | 0.993= | 0.992= | 0.996 |
| D-M40 | 0.826- | **0.941=** | 0.940= | 0.824- | 0.927= | 0.800- | 0.916- | 0.863- | 0.934 |
| D-M60 | 0.811- | **0.939+** | 0.937+ | 0.823- | 0.923= | 0.801- | 0.906= | 0.895- | 0.921 |
| D-L80 | 0.716- | 0.956= | **0.964=** | 0.697- | 0.951- | 0.716- | 0.936- | 0.937- | 0.959 |
| D-G100 | 0.670- | 0.962= | **0.966=** | 0.693- | 0.952- | 0.644- | 0.932- | 0.928- | 0.964 |
| GLA-20 | 0.898- | 0.970- | **0.980=** | 0.903- | 0.959- | 0.863- | 0.950- | 0.934- | **0.980** |
| GLA-40 | 0.759- | 0.951- | **0.970=** | 0.767- | 0.936- | 0.690- | 0.914- | 0.898- | 0.968 |

Average Friedman rank (1 = best): NSGA-II+PR+OPS 1.50, NSGA-II+PR 2.25, QMEA-SK 2.38, MOEA/D+PR 3.88, QMEA-K+PR 5.50, MO-ALNS 5.75, NSGA-II 7.62, MOEA/D 7.75, QMEA-K 8.38
Friedman chi2 = 58.51, p = 9.1e-10.
Wilcoxon vs QMEA-SK on the per-instance means (p, Holm-adjusted p): MO-ALNS (0.00781, 0.0625), MOEA/D (0.00781, 0.0625), NSGA-II (0.00781, 0.0625), QMEA-K (0.00781, 0.0625), QMEA-K+PR (0.00781, 0.0625), NSGA-II+PR+OPS (0.0312, 0.0938), MOEA/D+PR (0.0391, 0.0938), NSGA-II+PR (0.812, 0.812)

Signs: + significantly better, - significantly worse, = no significant difference than QMEA-SK (two-sided Mann-Whitney U, 5 %).

Mean CPU seconds per run:

| Instance | NSGA-II | NSGA-II+PR | NSGA-II+PR+OPS | MOEA/D | MOEA/D+PR | QMEA-K | QMEA-K+PR | MO-ALNS | QMEA-SK |
|---|---|---|---|---|---|---|---|---|---|
| G200 | 334 | 417 | 454 | 245 | 256 | 237 | 273 | 332 | 261 |
| D-G100 | 1058 | 1097 | 1124 | 836 | 871 | 784 | 795 | 611 | 931 |
| GLA-40 | 2720 | 2590 | 2605 | 2182 | 2076 | 1949 | 1897 | 1618 | 2177 |

## A2. Same repair, equal CPU time (remarks 3 and 5)

### single-day instances

| Instance | NSGA-II+PR | NSGA-II+PR+OPS | MOEA/D+PR | QMEA-K+PR | QMEA-SK |
|---|---|---|---|---|---|
| S10 | **1.000=** | **1.000=** | **1.000=** | **1.000=** | **1.000** |
| S15 | 0.999= | 0.999= | **1.000+** | 0.999= | 0.999 |
| S20 | **1.000=** | **1.000+** | 0.999= | **1.000=** | 0.999 |
| M40 | 0.940= | **0.961=** | 0.946= | 0.935- | 0.952 |
| M60 | 0.900= | 0.899= | **0.907+** | 0.880= | 0.882 |
| L80 | 0.929= | 0.933= | **0.934=** | 0.913- | 0.931 |
| G100 | 0.912= | **0.916=** | 0.896= | 0.885- | 0.911 |
| G150 | 0.928- | 0.939- | 0.927- | 0.923- | **0.952** |
| G200 | 0.940- | 0.937- | 0.941- | 0.915- | **0.958** |

Average Friedman rank (1 = best): NSGA-II+PR 2.61, NSGA-II+PR+OPS 2.61, MOEA/D+PR 2.78, QMEA-SK 2.83, QMEA-K+PR 4.17
Friedman chi2 = 6.64, p = 0.16.
Wilcoxon vs QMEA-SK on the per-instance means (p, Holm-adjusted p): QMEA-K+PR (0.0391, 0.156), NSGA-II+PR (0.547, 1), MOEA/D+PR (0.652, 1), NSGA-II+PR+OPS (0.742, 1)

### multi-day instances

| Instance | NSGA-II+PR | NSGA-II+PR+OPS | MOEA/D+PR | QMEA-K+PR | QMEA-SK |
|---|---|---|---|---|---|
| D-S8 | **1.000=** | **1.000=** | 0.999= | 0.996- | **1.000** |
| D-S10 | 0.996= | **0.997=** | 0.995= | 0.993= | 0.996 |
| D-M40 | **0.935=** | 0.931= | 0.923= | 0.916- | 0.934 |
| D-M60 | 0.927= | **0.929=** | 0.918= | 0.906= | 0.921 |
| D-L80 | 0.953- | **0.960=** | 0.951- | 0.936- | **0.959** |
| D-G100 | 0.958- | 0.963= | 0.952- | 0.932- | **0.964** |
| GLA-20 | 0.967- | 0.978= | 0.957- | 0.950- | **0.980** |
| GLA-40 | 0.949- | **0.969=** | 0.936- | 0.914- | 0.968 |

Average Friedman rank (1 = best): NSGA-II+PR+OPS 1.62, QMEA-SK 2.00, NSGA-II+PR 2.38, MOEA/D+PR 4.00, QMEA-K+PR 5.00
Friedman chi2 = 27.18, p = 1.8e-05.
Wilcoxon vs QMEA-SK on the per-instance means (p, Holm-adjusted p): MOEA/D+PR (0.00781, 0.0312), QMEA-K+PR (0.00781, 0.0312), NSGA-II+PR (0.297, 0.594), NSGA-II+PR+OPS (1, 1)

Signs: + significantly better, - significantly worse, = no significant difference than QMEA-SK (two-sided Mann-Whitney U, 5 %).

(+PR runs kept at the full budget because they were not slower than QMEA-SK: 580)

## B. Ablation with real removals (remark 4)

### single-day instances

| Instance | QMEA-SK/-PR | QMEA-SK/-SK | QMEA-SK/-LS | QMEA-SK/-QO | QMEA-SK/-FW | QMEA-SK/-QL | QMEA-SK |
|---|---|---|---|---|---|---|---|
| S10 | 0.994- | **1.000=** | **1.000=** | **1.000=** | **1.000=** | **1.000=** | **1.000** |
| S15 | **0.999=** | **0.999=** | **0.999=** | **0.999=** | **0.999=** | **0.999=** | **0.999** |
| S20 | 0.988- | **1.000=** | **1.000=** | 0.997= | 0.999= | **1.000=** | 0.999 |
| M40 | 0.933- | 0.953= | 0.954= | **0.955=** | 0.950= | 0.952= | 0.952 |
| M60 | 0.868= | 0.901+ | 0.899= | 0.892= | **0.910+** | 0.889= | 0.882 |
| L80 | 0.810- | **0.937=** | 0.931= | 0.936= | 0.932= | 0.924= | 0.931 |
| G100 | 0.710- | 0.909= | 0.906= | 0.905= | **0.915=** | 0.899= | 0.911 |
| G150 | 0.772- | 0.943- | 0.951= | 0.941- | 0.950= | 0.944- | **0.952** |
| G200 | 0.737- | 0.947- | 0.946- | 0.955= | 0.953= | 0.947- | **0.958** |

Average Friedman rank (1 = best): QMEA-SK 3.06, QMEA-SK/-SK 3.28, QMEA-SK/-FW 3.28, QMEA-SK/-QO 3.39, QMEA-SK/-LS 3.83, QMEA-SK/-QL 4.61, QMEA-SK/-PR 6.56
Friedman chi2 = 19.15, p = 0.0039.
Wilcoxon vs QMEA-SK on the per-instance means (p, Holm-adjusted p): QMEA-SK/-PR (0.00391, 0.0234), QMEA-SK/-QL (0.195, 0.977), QMEA-SK/-LS (0.844, 1), QMEA-SK/-FW (0.945, 1), QMEA-SK/-QO (0.945, 1), QMEA-SK/-SK (1, 1)

### multi-day instances

| Instance | QMEA-SK/-PR | QMEA-SK/-SK | QMEA-SK/-LS | QMEA-SK/-QO | QMEA-SK/-FW | QMEA-SK/-QL | QMEA-SK |
|---|---|---|---|---|---|---|---|
| D-S8 | 0.999= | **1.000=** | **1.000=** | **1.000=** | **1.000=** | **1.000=** | **1.000** |
| D-S10 | 0.971- | **0.998+** | 0.996= | 0.997+ | 0.997= | **0.998+** | 0.996 |
| D-M40 | 0.763- | 0.924= | 0.932= | 0.915- | 0.924= | 0.915- | **0.934** |
| D-M60 | 0.749- | 0.928= | 0.928= | 0.916= | **0.931=** | 0.918= | 0.921 |
| D-L80 | 0.594- | 0.957= | 0.961= | 0.950- | **0.963=** | 0.954= | 0.959 |
| D-G100 | 0.545- | 0.960= | 0.960= | 0.955- | 0.964= | 0.957- | **0.964** |
| GLA-20 | 0.881- | 0.976= | **0.981=** | 0.980= | 0.978= | 0.974= | 0.980 |
| GLA-40 | 0.744- | 0.966= | 0.967= | 0.960- | **0.968=** | 0.960- | **0.968** |

Average Friedman rank (1 = best): QMEA-SK/-FW 2.56, QMEA-SK 2.69, QMEA-SK/-LS 2.81, QMEA-SK/-SK 3.44, QMEA-SK/-QL 4.44, QMEA-SK/-QO 5.06, QMEA-SK/-PR 7.00
Friedman chi2 = 29.45, p = 5e-05.
Wilcoxon vs QMEA-SK on the per-instance means (p, Holm-adjusted p): QMEA-SK/-PR (0.00781, 0.0469), QMEA-SK/-QL (0.0312, 0.156), QMEA-SK/-QO (0.0469, 0.188), QMEA-SK/-SK (0.375, 1), QMEA-SK/-FW (1, 1), QMEA-SK/-LS (1, 1)

Signs: + significantly better, - significantly worse, = no significant difference than QMEA-SK (two-sided Mann-Whitney U, 5 %).

## C. Budget of Ma et al., 300|I| evaluations (remark 5)

### single-day instances

| Instance | NSGA-II | MOEA/D | SPEA2 | IMOABC | QMOEA | MO-ALNS | QMEA-K | QMEA-SK |
|---|---|---|---|---|---|---|---|---|
| S10 | 0.994- | 0.996- | 0.995- | 0.966- | 0.993- | 0.992- | 0.993- | **1.000** |
| S15 | **0.998=** | 0.998= | 0.998= | 0.832- | 0.970- | 0.969- | **0.999=** | **0.999** |
| S20 | 0.978- | 0.982- | 0.977- | 0.754- | 0.973- | 0.936- | 0.982- | **0.990** |
| M40 | 0.887- | 0.915= | 0.901= | 0.289- | 0.878- | 0.879- | 0.865- | **0.919** |
| M60 | 0.833= | 0.817= | **0.834=** | 0.210- | 0.786- | 0.814= | 0.787- | 0.823 |
| L80 | 0.754- | 0.793- | 0.760- | 0.197- | 0.664- | 0.856- | 0.729- | **0.892** |
| G100 | 0.678- | 0.694- | 0.641- | 0.082- | 0.551- | 0.820- | 0.603- | **0.847** |
| G150 | 0.738- | 0.751- | 0.698- | 0.159- | 0.596- | 0.854- | 0.671- | **0.901** |
| G200 | 0.679- | 0.725- | 0.627- | 0.086- | 0.509- | 0.851- | 0.628- | **0.907** |

Average Friedman rank (1 = best): QMEA-SK 1.33, MOEA/D 3.00, NSGA-II 3.78, SPEA2 4.11, MO-ALNS 4.33, QMEA-K 5.00, QMOEA 6.44, IMOABC 8.00
Friedman chi2 = 43.89, p = 2.2e-07.
Wilcoxon vs QMEA-SK on the per-instance means (p, Holm-adjusted p): IMOABC (0.00391, 0.0273), MO-ALNS (0.00391, 0.0273), MOEA/D (0.00391, 0.0273), QMOEA (0.00391, 0.0273), QMEA-K (0.00781, 0.0273), NSGA-II (0.0195, 0.0391), SPEA2 (0.0195, 0.0391)

### multi-day instances

| Instance | NSGA-II | MOEA/D | SPEA2 | IMOABC | QMOEA | MO-ALNS | QMEA-K | QMEA-SK |
|---|---|---|---|---|---|---|---|---|
| D-S8 | 0.992= | 0.985- | 0.996= | 0.927- | 0.998- | 0.995- | 0.994= | **0.999** |
| D-S10 | 0.938- | 0.953- | 0.950- | 0.744- | 0.925- | 0.981= | 0.932- | **0.985** |
| D-M40 | 0.722- | 0.733- | 0.739- | 0.311- | 0.664- | 0.790- | 0.682- | **0.889** |
| D-M60 | 0.700- | 0.717- | 0.696- | 0.283- | 0.641- | 0.835- | 0.679- | **0.871** |
| D-L80 | 0.547- | 0.545- | 0.526- | 0.247- | 0.474- | 0.895- | 0.530- | **0.930** |
| D-G100 | 0.515- | 0.532- | 0.493- | 0.218- | 0.442- | 0.885- | 0.477- | **0.934** |
| GLA-20 | 0.863- | 0.850- | 0.865- | 0.517- | 0.855- | 0.888- | 0.819- | **0.966** |
| GLA-40 | 0.721- | 0.703- | 0.743- | 0.366- | 0.732- | 0.833- | 0.649- | **0.943** |

Average Friedman rank (1 = best): QMEA-SK 1.00, MO-ALNS 2.25, SPEA2 4.00, NSGA-II 4.50, MOEA/D 4.50, QMOEA 5.75, QMEA-K 6.00, IMOABC 8.00
Friedman chi2 = 44.83, p = 1.5e-07.
Wilcoxon vs QMEA-SK on the per-instance means (p, Holm-adjusted p): IMOABC (0.00781, 0.0547), MO-ALNS (0.00781, 0.0547), MOEA/D (0.00781, 0.0547), NSGA-II (0.00781, 0.0547), QMEA-K (0.00781, 0.0547), QMOEA (0.00781, 0.0547), SPEA2 (0.00781, 0.0547)

Signs: + significantly better, - significantly worse, = no significant difference than QMEA-SK (two-sided Mann-Whitney U, 5 %).

Truncation check (mean HV ratio):

| Algorithm | Instance | run with 300|I| | 25 % checkpoint of the 1200|I| run | difference |
|---|---|---|---|---|
| QMEA-SK | D-L80 | 0.9302 | 0.9302 | +0.0000 |
| QMEA-SK | L80 | 0.8919 | 0.8919 | +0.0000 |
| QMEA-SK | S20 | 0.9899 | 0.9899 | +0.0000 |
| NSGA-II | D-L80 | 0.5466 | 0.5466 | +0.0000 |
| NSGA-II | L80 | 0.7540 | 0.7540 | +0.0000 |
| NSGA-II | S20 | 0.9780 | 0.9780 | +0.0000 |

## D. Equal CPU time (remark 5)

### single-day instances

| Instance | NSGA-II | MOEA/D | SPEA2 | IMOABC | QMOEA | MO-ALNS | QMEA-K | QMEA-SK |
|---|---|---|---|---|---|---|---|---|
| S10 | 0.994- | 0.998- | 0.994- | 0.980- | 0.997- | 0.998- | 0.994- | **1.000** |
| S15 | 0.999= | **1.000+** | 0.998- | 0.895- | 0.999= | 0.987- | 0.999= | 0.999 |
| S20 | 0.987- | 0.990- | 0.976- | 0.772- | 0.985- | 0.990- | 0.993- | **0.999** |
| M40 | 0.945= | 0.948= | 0.912- | 0.319- | **0.953=** | 0.952= | 0.936- | 0.952 |
| M60 | 0.886= | **0.888=** | 0.857- | 0.233- | 0.881= | 0.872= | 0.885= | 0.882 |
| L80 | 0.866- | 0.888- | 0.829- | 0.229- | 0.814- | 0.879- | 0.863- | **0.931** |
| G100 | 0.813- | 0.828- | 0.746- | 0.124- | 0.750- | 0.856- | 0.773- | **0.911** |
| G150 | 0.854- | 0.875- | 0.802- | 0.200- | 0.776- | 0.872- | 0.818- | **0.952** |
| G200 | 0.821- | 0.863- | 0.744- | 0.139- | 0.724- | 0.889- | 0.791- | **0.958** |

Average Friedman rank (1 = best): QMEA-SK 1.78, MOEA/D 2.44, MO-ALNS 3.56, NSGA-II 4.39, QMEA-K 4.39, QMOEA 5.11, SPEA2 6.33, IMOABC 8.00
Friedman chi2 = 42.86, p = 3.5e-07.
Wilcoxon vs QMEA-SK on the per-instance means (p, Holm-adjusted p): IMOABC (0.00391, 0.0273), MO-ALNS (0.00391, 0.0273), SPEA2 (0.00391, 0.0273), NSGA-II (0.0117, 0.0469), QMEA-K (0.0195, 0.0586), QMOEA (0.0195, 0.0586), MOEA/D (0.0391, 0.0586)

### multi-day instances

| Instance | NSGA-II | MOEA/D | SPEA2 | IMOABC | QMOEA | MO-ALNS | QMEA-K | QMEA-SK |
|---|---|---|---|---|---|---|---|---|
| D-S8 | 0.998= | 0.995- | 0.996- | 0.949- | **1.000=** | **1.000=** | 0.998- | **1.000** |
| D-S10 | 0.952- | 0.964- | 0.950- | 0.790- | 0.962- | 0.991= | 0.966- | **0.996** |
| D-M40 | 0.810- | 0.815- | 0.800- | 0.328- | 0.775- | 0.871- | 0.797- | **0.934** |
| D-M60 | 0.795- | 0.815- | 0.777- | 0.292- | 0.759- | 0.906= | 0.801- | **0.921** |
| D-L80 | 0.696- | 0.703- | 0.626- | 0.255- | 0.605- | 0.946- | 0.735- | **0.959** |
| D-G100 | 0.657- | 0.706- | 0.586- | 0.232- | 0.575- | 0.936- | 0.662- | **0.964** |
| GLA-20 | 0.891- | 0.897- | 0.888- | 0.533- | 0.892- | 0.936- | 0.863- | **0.980** |
| GLA-40 | 0.752- | 0.767- | 0.771- | 0.376- | 0.781- | 0.909- | 0.694- | **0.968** |

Average Friedman rank (1 = best): QMEA-SK 1.12, MO-ALNS 2.00, MOEA/D 4.00, QMEA-K 4.88, NSGA-II 5.00, QMOEA 5.25, SPEA2 5.75, IMOABC 8.00
Friedman chi2 = 43.80, p = 2.3e-07.
Wilcoxon vs QMEA-SK on the per-instance means (p, Holm-adjusted p): IMOABC (0.00781, 0.0547), MOEA/D (0.00781, 0.0547), NSGA-II (0.00781, 0.0547), QMEA-K (0.00781, 0.0547), SPEA2 (0.00781, 0.0547), MO-ALNS (0.0156, 0.0547), QMOEA (0.0156, 0.0547)

Signs: + significantly better, - significantly worse, = no significant difference than QMEA-SK (two-sided Mann-Whitney U, 5 %).

## E. Static vs sequential vs endogenous familiarity (remark 1)

| Instance | HV static | HV sequential | HV endogenous | satisfaction gain of endogenous over sequential at equal or lower cost (mean / max) | caregivers per kept patient (seq. / endo.) |
|---|---|---|---|---|---|
| D-M40 | 0.942 | 0.913 | 0.999 | 5.1 / 13.5 | 1.50 / 1.41 |
| D-L80 | 0.978 | 0.995 | 0.988 | -2.1 / 7.0 | 2.03 / 1.98 |
| GLA-40 | 0.658 | 0.852 | 0.999 | 47.5 / 80.5 | 1.69 / 1.53 |

Sequential planner at matched evaluations (HV ratio against the same reference; mean, min, max over the 5 seeds):

| Instance | static, 10 runs | 5 paths of one seed (0.5x) | 11 paths of one seed (1.1x) | all 55 paths (5.5x) | endogenous, 10 runs (1x) | CPU s per path / per QMEA-SK run |
|---|---|---|---|---|---|---|
| D-M40 | 0.942 | 0.830 (0.790--0.859) | 0.886 (0.872--0.901) | 0.913 | 0.999 | 53 / 124 |
| D-L80 | 0.978 | 0.923 (0.917--0.932) | 0.979 (0.973--0.986) | 0.995 | 0.988 | 195 / 690 |
| GLA-40 | 0.658 | 0.707 (0.684--0.727) | 0.818 (0.815--0.822) | 0.852 | 0.999 | 445 / 2177 |

