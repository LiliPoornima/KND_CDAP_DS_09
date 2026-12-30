# Batch 01 · Exact profile explanations

The 04.1 form and 04.2 centroids are read-only dependencies. profile.json records
their hashes with normalized line endings, score order, background mean and
boundary threshold. Reuse the original scoring, routing, missing-state and
gap functions. All 50,000 development scores, labels, profile gaps, individual
gaps and ordered top gaps agreed with their saved references. No cluster refit
or logistic classifier enters this path.

For the observed nearest center a and runner-up b, freeze both for the entire
explanation. The margin is ||x−b||² − ||x−a||². Expansion gives a slope vector
w = 2(a−b) and intercept ||b||² − ||a||². For μ equal to the unweighted mean of
all development vectors, the base is w·μ plus the intercept. Each interventional
SHAP contribution is w_j(x_j−μ_j). The full background and a one-row mean
masker are equivalent for this affine output. The pair is never reselected on
masked inputs. Stable order resolves ties. Negative contributions favor the
alternative even when the total favors the assigned group.

Across all rows the maximum reconstruction error was 7.22e−16. SHAP
ExactExplainer evaluated the original squared-distance function on 259 examples
spanning all ten observed ordered pairs and margin ranges. Maximum contribution
error was 3.33e−16. The lower development fifth percentile (0.061855) marks
close boundaries for review. It is a descriptive flag without probability meaning.

importance.csv and importance.png summarize mean absolute contributions overall
and within profile. Safety averaged 0.320, usage 0.235, access 0.216, connectivity
0.094 and resilience 0.043. Magnitudes reflect the mix of alternatives and
center separations. Use pairs.csv and pairs.png for fixed-pair comparisons.
The four C02-Pxx waterfalls use the closest observed development respondent
to each center. See parity.json, exact.csv, profile_gaps.csv and timings.json.
Partial profiles retain available dimensions and response evidence without
a profile, margin or cluster SHAP.
