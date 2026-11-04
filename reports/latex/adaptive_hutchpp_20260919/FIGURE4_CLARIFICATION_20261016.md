# Figure 4 clarification — October 16, 2026

Each row is a variance-estimation method used separately for the same candidate q=k+1 and baseline q=k. Both use the same fresh Rademacher probes. Ordinary sample variance uses the spread of all 16 observations around their mean, with denominator 15. MoM 1 takes the median of eight half-squared differences from disjoint within-action pairs. MoM 2 takes the median of four averages of two such pair estimates. A pair is two probes of the same action, not a candidate/baseline pair.

Each action's variance estimate is divided by its own final-probe count. Checking cost is external in this discrimination study and charged in the following budget study. Displayed numerical values are repeated-decision percentages, not raw variance estimates. The 0.5% ceiling is a maximum desired false-safe acceptance rate; the 75% target is a minimum desired high-risk improvement detection rate. They evaluate the guard and differ from its factor-two acceptance rule. Point estimates meet the two displayed criteria for sample variance, neither for MoM 1, and only detection for MoM 2. Bootstrap intervals retain uncertainty; no confidence safety claim follows.

Updated labels, caption and explanatory prose only. Every scientific coordinate, interval, threshold and source CSV is retained. No estimator, experiment, bootstrap or oracle query changed. The current PDF and editable source package include this clarification.

Axes use easy-English labels: “Wrong selection rate (%)” and “Improvement detection rate (%)”. The caption specifies their different eligible populations: truly worse candidates for the former; truly better candidates on high-risk baseline paths for the latter.

Follow-up naming: panel b is “Finding an improvement”, with “Improvement detection rate (%)” on its axis. Detection means selecting the truly better candidate among eligible high-risk baseline paths; it does not diagnose an individual inaccurate trace result. The corresponding table row uses “Improvement detection on high-risk paths”. Numeric results and eligibility are unchanged.
