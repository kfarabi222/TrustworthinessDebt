# Trustworthiness Debt: Detecting Compound Failures of Deployed Machine Learning Models from Runtime Metrics

**Run it in Google Colab.** The notebook contains its own copy of the code and data, so it is the only file needed.

1. Download `TrustworthinessDebt_Colab.ipynb` from this page.
2. Open https://colab.research.google.com, choose *File > Upload notebook*, and select the file.
3. Choose *Runtime > Run all*. A Google account is needed, but no GPU and no other file. The run takes about 4 minutes.

The last cell compares 187 regenerated numbers with the paper. The notebook is stored with its outputs, so the results can also be read without running it.

Code and data for the ICML 2027 submission of the same title. Every number, table, and figure of
Sections 3 and 4 of the paper is produced by `python run_all.py`.

The pipeline is generic for learning enabled models. This release evaluates a regression network on radiosonde data; for a classifier, such as a computer vision lane detector, F1 score and the false negative rate of the hazardous class take the place of mean absolute error and unsafe output rate in `tdebt/radiosonde.py`.

A **trustworthiness debt** is the joint degradation of two or more trustworthiness attributes under
one known failure pattern. The debt monitor reports a debt only when every attribute of the debt is
degraded, at least two distinct metrics support these attributes, and the history event of the
debt (a fine tuning or a domain transfer), if it needs one, is on record.

## The pipeline (Section 2 of the paper)

| Stage | What happens | Where in this repository |
|---|---|---|
| 1. Attribute selection | Seven attributes from four guidance documents (NIST AI RMF, EU AI Act, EASA concept paper, IEEE 7010) | `ATTRIBUTES` in `tdebt/knowledge.py` |
| 2. Metric to attribute links | 22 runtime metrics linked to the attributes they measure; MMD and KS also reach Resilience above a severe level | `LINKS_ALL`, `SEVERE_LINKS` in `tdebt/knowledge.py` |
| 3. Debts | Six debts, each with the attributes that must all degrade and its history event | `DEBTS` in `tdebt/knowledge.py` |
| 4. Detection | The debt rule (Definition 2 of the paper): detected debts and withheld debts with their reasons | `debt_rule` in `tdebt/rule.py` |
| Inner arc | An attribute of a debt has no applicable metric: add a metric in Stage 2 | edit `LINKS_ALL` |
| Outer arc | Attributes degrade together in a pattern that no debt describes: revisit Stages 1 and 3 | edit `ATTRIBUTES`, `DEBTS` |

## Repository layout

| Path | Content |
|---|---|
| `run_all.py` | runs the tests, the case studies, the experiment, the paper numbers, and the figures |
| `TrustworthinessDebt_Colab.ipynb` | step by step walkthrough for Google Colab: explains each stage, draws the curves behind every result, regenerates Tables 3 to 5, Figure 5, and the numbers of Section 4, and checks them against the paper |
| `build_notebook.py` | refreshes the copy of the code and data inside the notebook |
| `tdebt/knowledge.py` | Tables 1 and 2 of the paper: attributes, metric links, debts |
| `tdebt/rule.py` | the debt rule |
| `tdebt/radiosonde.py` | data, model, the ten metrics, windows, and the injected faults |
| `run_experiment.py` | Section 4: thresholds, held out false alarms, injected faults, and the 15 test windows, for each seed |
| `case_studies.py` | Section 3: two documented failures (ALINA, AssistTaxi) traced through the debt rule |
| `paper_numbers.py` | recomputes every number of Section 4 from `results/` into `results/paper_numbers.json` |
| `robustness.py` | Section 4.6 and Table 5: equal false alarm rate, idealized thresholds, and changed links |
| `make_paper_figures.py` | Figures 3 to 8 as PNG files, drawn from `results/` |
| `make_figures.py` | wide version of Figure 5 for the notebook (TikZ file and PNG) |
| `tests/test_tdebt.py` | unit tests: tables, the rule, the history gate, the analytic gradient, the data split |
| `data/` | the 1,000 radiosonde levels and their description |
| `results/` | the outputs behind the paper, committed so they can be inspected without running anything |

## How to run

Locally (Python 3.10 or later):

```bash
pip install -r requirements.txt
python run_all.py            # all six seeds, about 4 minutes
python run_all.py --quick    # main seed only, about 30 seconds
```

In Google Colab: see the three steps at the top of this page.

After a change in the code or data, run `python build_notebook.py`. It refreshes the copy inside the notebook. `python build_notebook.py --check` only tests whether this copy is up to date.

The numbers in the paper were produced with the versions in `requirements_exact.txt`. The same numbers
were obtained with Python 3.12 and NumPy 2.0.2, and with Python 3.13 and NumPy 2.1.3 (both with
scikit-learn 1.6.1). Other versions or processors may change the last digits.

## Where each result of the paper comes from

| Paper | Output |
|---|---|
| Section 3 (case studies) | `results/cases.json` |
| Setup numbers: band 4.4 C, mean absolute errors, shares inside the band, 220 and 462 windows | `results/paper_numbers.json`: `guarantee_band_C`, `mae_C`, `within_band`, `held_out_windows`, `final_windows` |
| Appendix A (definitions of the ten metrics) | `tdebt/radiosonde.py`: `metric_values` |
| Per metric crossing rates and the KS remark (Appendix A) | `per_metric_crossing_main`, `final_thresholds`, `final_severe` |
| Figure 3 and Table 3 in Appendix B (false positive rate, false negative rate, precision, F1) | `detection`, `detection_windows`; false alarms per seed in `false_alarm_counts_main`, `false_alarms_seeds_mean`, `false_alarms_seeds_sd` |
| Figure 4 and Table 4 in Appendix B (injected faults) | `faults` (mean and standard deviation over seeds) and `results/faults.csv` (one row per window) |
| Faults of one attribute with Safety degraded (1,280 windows, 88.4% without a debt, Appendix B); missed Capability Loss with no Reliability metric (93.5%) | `one_attribute_correctness_and_safety`, `missed_CL_3_5_no_reliability` (the notebook, Part 10) |
| Section 4.4, Figure 4(f) and (g), and Table 4 rows (explanation manipulation, expected debt Faithfulness) | `results/manipulation.csv`; `results/paper_numbers.json`: `manipulation` (`faith_exact_sd` holds the standard deviation over seeds) |
| Metrics behind the 1,418 Operating Envelope reports on compound faults (Section 5) | `OE_reports_compound` |
| Section 4.6, Figure 8, and Table 5 in Appendix C (robustness checks) | `results/robustness.json` |
| Figures 5 and 7 and Section 4.5 (real drift) | `test_groups_*` and `test_debts_by_seed`; `results/figures/fig_test_windows.png` and `fig_metrics.png` |

## Data

The data are 1,000 levels of IGRA version 2 soundings from Cape Canaveral (station USM00074794),
NOAA National Centers for Environmental Information, doi:10.7289/V5X63K0Q. See `data/README.md`.

## License

MIT, see `LICENSE`.
