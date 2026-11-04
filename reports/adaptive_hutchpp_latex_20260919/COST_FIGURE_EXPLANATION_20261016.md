# Ideal selection and ECDF explanation — October 16, 2026

Renamed the paid-oracle label to “Ideal selection (true risks)”. It uses exact offline conditional risks to choose between the frozen candidate and baseline, after charging the same construction and checking costs. It does not know an individual realized error, avoid starting, or search arbitrary allocations.

Panel b is explicitly the empirical cumulative distribution function. Its horizontal risk ratio divides each path’s average paid-selection risk over 200 checking repetitions by its original unstarted baseline risk; the numerator is not one individual chosen action’s risk. At x, its vertical percentage counts the 600 paths with ratios at most x. A ratio below one improves average policy risk; above one worsens it. The 95.83% harmed-path statistic refers to average policy risk, not individual observed errors. The two panels retain different risk summaries and the ECDF has no confidence band.

The same explanation is applied to slide 24 of the current presentation in a new edition. Values, intervals, path populations, query costs and scientific plot coordinates remain unchanged. No experiment, query, bootstrap, estimator or mathematical result changed.
