# Tables for the manuscript

[Full workbook including question wording, subgroups, confusion matrices and fold variation](../../../../outputs/financial_inclusion/final_verification/TABLES.xlsx)

Development unless marked test. Rates are fractions except profile shares, centroid scores and gap points in the profile table. Blank entries indicate unavailable or inapplicable values. SD is across five folds. Profile precision and recall are macro averages. Assistance uses class 1.

## Sequential filters and split branches

| path    | stage                   |   rows |   economies |   without_phone |
|:--------|:------------------------|-------:|------------:|----------------:|
| Both    | Raw                     | 144090 |         140 |           14862 |
| Profile | Phone                   | 129126 |         140 |               0 |
| Profile | Digital Connectivity    |  64232 |          75 |               0 |
| Profile | Financial Access        |  64028 |          75 |               0 |
| Profile | Digital Financial Usage |  63600 |          75 |               0 |
| Profile | Digital Safety          |  63260 |          75 |               0 |
| Profile | Financial Resilience    |  58525 |          75 |               0 |
| Profile | development             |  50000 |          75 |               0 |
| Profile | test                    |   8525 |          75 |               0 |
| Help    | No FI account           |  48118 |         140 |            9873 |
| Help    | Labelled                |  21017 |          58 |            3947 |
| Help    | eligible                |  21009 |          58 |            3947 |
| Help    | development             |  17982 |          58 |            3372 |
| Help    | test                    |   3027 |          58 |             575 |

## Age and response scope

| sample   |      n |   min age |   max age |   under 18 |   merchant yes aggregate no |   mobile only without phone |
|:---------|-------:|----------:|----------:|-----------:|----------------------------:|----------------------------:|
| Raw      | 144090 |        15 |       100 |       5481 |                         549 |                         668 |
| Profile  |  58525 |        15 |       100 |       2497 |                         337 |                           0 |
| Help     |  21009 |        15 |       100 |       1903 |                           0 |                          65 |

## Equal means over applicable indicators

| dimension               | variable             | profile transformation           | eligible                     | missing                                                                                                   |
|:------------------------|:---------------------|:---------------------------------|:-----------------------------|:----------------------------------------------------------------------------------------------------------|
| Digital Connectivity    | con1                 | requires_yes                     | All                          | Shown unanswered, unknown or refused → unavailable. Hidden → skip.                                        |
| Digital Connectivity    | internet_use         | 0→0, 1→1                         | All                          | Shown unanswered, unknown or refused → unavailable. Hidden → skip.                                        |
| Digital Connectivity    | con9                 | 1→1, 2→0                         | con1 in [1]                  | Shown unanswered, unknown or refused → unavailable. Hidden → skip.                                        |
| Digital Connectivity    | con12                | 1→1, 2→0.75, 3→0.5, 4→0.25, 7→0  | con1 in [1]                  | Shown unanswered, unknown or refused → unavailable. Hidden → skip.                                        |
| Financial Access        | account              | 0→0, 1→1                         | All                          | Shown unanswered, unknown or refused → unavailable. Hidden → skip.                                        |
| Financial Access        | fin2                 | 1→1, 2→0                         | All                          | Shown unanswered, unknown or refused → unavailable. Hidden → skip.                                        |
| Digital Financial Usage | merchantpay_dig      | 0→0, 1→1                         | All                          | Shown unanswered, unknown or refused → unavailable. Hidden → skip.                                        |
| Digital Financial Usage | pay_utilities        | 1→1, 2→0, 3→0                    | All                          | Shown unanswered, unknown or refused → unavailable. Hidden → skip. No activity excluded from denominator. |
| Digital Financial Usage | receive_wages        | 1→1, 2→0, 3→0                    | All                          | Shown unanswered, unknown or refused → unavailable. Hidden → skip. No activity excluded from denominator. |
| Digital Financial Usage | receive_transfers    | 1→1, 2→0, 3→0                    | All                          | Shown unanswered, unknown or refused → unavailable. Hidden → skip. No activity excluded from denominator. |
| Digital Financial Usage | domestic_remittances | 1→1, 2→0                         | All                          | Shown unanswered, unknown or refused → unavailable. Hidden → skip. No activity excluded from denominator. |
| Digital Safety          | con18                | 1→1, 2→0                         | con1 in [1]                  | Shown unanswered, unknown or refused → unavailable. Hidden → skip.                                        |
| Digital Safety          | con19                | 1→1, 2→0                         | con1 in [1] AND con18 in [1] | Shown unanswered, unknown or refused → unavailable. Hidden → skip. Infer 0 only for {'con18': [2]}        |
| Financial Resilience    | saved                | 0→0, 1→1                         | All                          | Shown unanswered, unknown or refused → unavailable. Hidden → skip.                                        |
| Financial Resilience    | fin24                | routing_only                     | All                          | Shown unanswered, unknown or refused → unavailable. Hidden → skip.                                        |
| Financial Resilience    | fin24a               | 1→0.25, 2→0.5, 3→1               | fin24 in [1, 2, 3, 4, 5, 6]  | Shown unanswered, unknown or refused → unavailable. Hidden → skip. Infer 0 only for {'fin24': [7]}        |
| Financial Resilience    | fin24b               | 1→0, 2→0.333333, 3→0.666667, 4→1 | All                          | Shown unanswered, unknown or refused → unavailable. Hidden → skip.                                        |

## Scores on the unit interval

| Row              |       count |    mean |     std |     min |     25% |     50% |     75% |     max |   floor |   ceiling |   distinct |
|:------------------------|------------:|--------:|--------:|--------:|--------:|--------:|--------:|--------:|--------:|----------:|-----------:|
| Digital Connectivity    | 50000.00000 | 0.79096 | 0.29223 | 0.00000 | 0.58333 | 1.00000 | 1.00000 | 1.00000 | 0.00354 |   0.60782 |         13 |
| Financial Access        | 50000.00000 | 0.51660 | 0.41128 | 0.00000 | 0.00000 | 0.50000 | 1.00000 | 1.00000 | 0.32224 |   0.35544 |          3 |
| Digital Financial Usage | 50000.00000 | 0.39198 | 0.39418 | 0.00000 | 0.00000 | 0.33333 | 0.66667 | 1.00000 | 0.42958 |   0.20662 |         11 |
| Digital Safety          | 50000.00000 | 0.56735 | 0.47044 | 0.00000 | 0.00000 | 1.00000 | 1.00000 | 1.00000 | 0.38434 |   0.51904 |          3 |
| Financial Resilience    | 50000.00000 | 0.53128 | 0.24625 | 0.00000 | 0.33333 | 0.52778 | 0.72222 | 1.00000 | 0.01112 |   0.05346 |         24 |

## Spearman correlations

| Row              |   Digital Connectivity |   Financial Access |   Digital Financial Usage |   Digital Safety |   Financial Resilience |
|:------------------------|-----------------------:|-------------------:|--------------------------:|-----------------:|-----------------------:|
| Digital Connectivity    |                1.00000 |            0.25844 |                   0.25956 |          0.49853 |                0.14497 |
| Financial Access        |                0.25844 |            1.00000 |                   0.59944 |          0.21388 |                0.25966 |
| Digital Financial Usage |                0.25956 |            0.59944 |                   1.00000 |          0.27184 |                0.32032 |
| Digital Safety          |                0.49853 |            0.21388 |                   0.27184 |          1.00000 |                0.16975 |
| Financial Resilience    |                0.14497 |            0.25966 |                   0.32032 |          0.16975 |                1.00000 |

## Partition quality by method and k

| method   |   k | sizes                          |   minimum |   silhouette |      DB |          CH |           bic | converged   |   uncertainty | verification                   |
|:---------|----:|:-------------------------------|----------:|-------------:|--------:|------------:|--------------:|:------------|--------------:|:-------------------------------|
| KMeans   |   2 | 28164 21836                    |   0.43672 |      0.35382 | 1.25499 | 28896.24078 |               |             |               | recomputed                     |
| KMeans   |   3 | 13949 16956 19095              |   0.27898 |      0.34502 | 1.12474 | 29523.14203 |               |             |               | recomputed                     |
| KMeans   |   4 | 10317 10699 17777 11207        |   0.20634 |      0.35408 | 1.13723 | 28903.41684 |               |             |               | recomputed                     |
| KMeans   |   5 | 11173 9557 12422 9237 7611     |   0.15222 |      0.32435 | 1.22661 | 26691.80911 |               |             |               | recomputed                     |
| KMeans   |   6 | 8657 9365 7455 7655 11410 5458 |   0.10916 |      0.31233 | 1.29896 | 24591.07755 |               |             |               | recomputed                     |
| KMeans8k |   2 | 3486 4514                      |   0.43575 |      0.35383 | 1.24909 |  4661.29547 |               |             |               | recomputed                     |
| KMeans8k |   3 | 2304 3013 2683                 |   0.28800 |      0.34437 | 1.12801 |  4783.12112 |               |             |               | recomputed                     |
| KMeans8k |   4 | 1843 2416 2157 1584            |   0.19800 |      0.34846 | 1.11588 |  4700.12162 |               |             |               | recomputed                     |
| KMeans8k |   5 | 1435 1202 2005 1806 1552       |   0.15025 |      0.32471 | 1.20926 |  4348.52172 |               |             |               | recomputed                     |
| KMeans8k |   6 | 1176 1158 1818 1558 868 1422   |   0.10850 |      0.31228 | 1.28316 |  4013.50663 |               |             |               | recomputed                     |
| GMM      |   2 | 18620 31380                    |   0.37240 |      0.21675 | 1.80175 | 13167.16271 |   57291.94436 | True        |       0.00607 | archived metrics; size checked |
| GMM      |   3 | 9015 21768 19217               |   0.18030 |      0.19542 | 2.38371 | 15875.02446 | -100241.70943 | True        |       0.00205 | archived metrics; size checked |
| GMM      |   4 | 17398 15153 6808 10641         |   0.13616 |      0.25584 | 1.39678 | 19193.35459 | -151515.03513 | True        |       0.00201 | archived metrics; size checked |
| GMM      |   5 | 6808 17398 9900 6577 9317      |   0.13154 |      0.25054 | 1.78243 | 19067.10327 | -189192.71638 | True        |       0.00801 | archived metrics; size checked |
| GMM      |   6 | 6947 5332 17398 3632 6808 9883 |   0.07264 |      0.24616 | 1.61483 | 17100.09158 | -227638.95607 | True        |       0.00435 | archived metrics; size checked |
| Ward     |   2 | 4515 3485                      |   0.43562 |      0.34501 | 1.36391 |  3922.25722 |               |             |               | archived metrics; size checked |
| Ward     |   3 | 2722 3485 1793                 |   0.22412 |      0.32774 | 1.22734 |  3857.13812 |               |             |               | archived metrics; size checked |
| Ward     |   4 | 2722 2163 1322 1793            |   0.16525 |      0.32696 | 1.15324 |  3922.91576 |               |             |               | archived metrics; size checked |
| Ward     |   5 | 1466 2163 1322 1256 1793       |   0.15700 |      0.31049 | 1.22627 |  3817.99419 |               |             |               | archived metrics; size checked |
| Ward     |   6 | 1466 1442 721 1322 1256 1793   |   0.09012 |      0.30800 | 1.33627 |  3565.19116 |               |             |               | archived metrics; size checked |

## Adjusted Rand agreement

| method   |   k | mode      |   count |    mean |     std |     min |     max | protocol   |
|:---------|----:|:----------|--------:|--------:|--------:|--------:|--------:|:-----------|
| GMM      |   2 | seed      |      20 | 0.60930 | 0.40085 | 0.21860 | 1.00000 | single     |
| GMM      |   2 | subsample |      20 | 0.53069 | 0.39216 | 0.21860 | 1.00000 | single     |
| GMM      |   3 | seed      |      20 | 0.80781 | 0.24770 | 0.40988 | 1.00000 | single     |
| GMM      |   3 | subsample |      20 | 0.81800 | 0.26014 | 0.38369 | 1.00000 | single     |
| GMM      |   4 | seed      |      20 | 0.95596 | 0.14550 | 0.39661 | 1.00000 | single     |
| GMM      |   4 | subsample |      20 | 0.90774 | 0.14779 | 0.57381 | 1.00000 | single     |
| GMM      |   5 | seed      |      20 | 0.86650 | 0.14247 | 0.67624 | 1.00000 | single     |
| GMM      |   5 | subsample |      20 | 0.84070 | 0.17092 | 0.46356 | 1.00000 | single     |
| GMM      |   6 | seed      |      20 | 0.81571 | 0.15958 | 0.55784 | 1.00000 | single     |
| GMM      |   6 | subsample |      20 | 0.77247 | 0.16191 | 0.47147 | 1.00000 | single     |
| KMeans   |   2 | seed      |      20 | 0.69923 | 0.30860 | 0.39332 | 1.00000 | single     |
| KMeans   |   2 | subsample |      20 | 0.75905 | 0.30180 | 0.39500 | 1.00000 | single     |
| KMeans   |   3 | seed      |      20 | 0.69561 | 0.25647 | 0.37118 | 1.00000 | single     |
| KMeans   |   3 | subsample |      20 | 0.76134 | 0.27582 | 0.37063 | 1.00000 | single     |
| KMeans   |   4 | seed      |      20 | 0.88625 | 0.14310 | 0.48101 | 1.00000 | single     |
| KMeans   |   4 | subsample |      20 | 0.78708 | 0.20801 | 0.47726 | 1.00000 | single     |
| KMeans   |   5 | seed      |      20 | 0.81136 | 0.19215 | 0.54602 | 0.99457 | single     |
| KMeans   |   5 | subsample |      20 | 0.77131 | 0.20804 | 0.54606 | 0.99924 | single     |
| KMeans   |   6 | seed      |      20 | 0.74922 | 0.15821 | 0.50399 | 0.99015 | single     |
| KMeans   |   6 | subsample |      20 | 0.72960 | 0.14619 | 0.50705 | 0.99443 | single     |
| Ward     |   2 | seed      |      20 | 1.00000 | 0.00000 | 1.00000 | 1.00000 | single     |
| Ward     |   2 | subsample |      20 | 0.93097 | 0.10951 | 0.46935 | 0.97877 | single     |
| Ward     |   3 | seed      |      20 | 1.00000 | 0.00000 | 1.00000 | 1.00000 | single     |
| Ward     |   3 | subsample |      20 | 0.75917 | 0.10485 | 0.38965 | 0.90164 | single     |
| Ward     |   4 | seed      |      20 | 1.00000 | 0.00000 | 1.00000 | 1.00000 | single     |
| Ward     |   4 | subsample |      20 | 0.75562 | 0.06824 | 0.64412 | 0.89174 | single     |
| Ward     |   5 | seed      |      20 | 0.99962 | 0.00036 | 0.99930 | 1.00000 | single     |
| Ward     |   5 | subsample |      20 | 0.72233 | 0.11966 | 0.56434 | 0.86318 | single     |
| Ward     |   6 | seed      |      20 | 0.99479 | 0.00546 | 0.98828 | 1.00000 | single     |
| Ward     |   6 | subsample |      20 | 0.74588 | 0.03742 | 0.68511 | 0.79046 | single     |
| KMeans   |   4 | seed      |      20 | 0.99937 | 0.00185 | 0.99397 | 1.00000 | 30 starts  |
| KMeans   |   4 | subsample |      20 | 0.99709 | 0.00261 | 0.99249 | 0.99969 | 30 starts  |
| KMeans   |   5 | seed      |      20 | 0.99841 | 0.00287 | 0.98994 | 1.00000 | 30 starts  |
| KMeans   |   5 | subsample |      20 | 0.99701 | 0.00276 | 0.98944 | 0.99990 | 30 starts  |

## Alternative specifications

|   k | variant             |     ARI |   changed |
|----:|:--------------------|--------:|----------:|
|   4 | account only        | 0.72229 |   0.12396 |
|   4 | any digital payment | 0.68000 |   0.14074 |
|   4 | ordinal             | 0.99103 |   0.00338 |
|   4 | merchant half       | 0.63942 |   0.15764 |
|   4 | standardized        | 0.64571 |   0.18324 |
|   5 | account only        | 0.82341 |   0.07790 |
|   5 | any digital payment | 0.64781 |   0.21994 |
|   5 | ordinal             | 0.98468 |   0.00596 |
|   5 | merchant half       | 0.75492 |   0.10836 |
|   5 | standardized        | 0.46194 |   0.29262 |

## Profile means and support options

| profile   |   Digital Connectivity |   Financial Access |   Digital Financial Usage |   Digital Safety |   Financial Resilience |     n |   percent |   weighted_percent | name                                             | description                                                                                                       | largest_positive_gaps                                  | support                                                |
|:----------|-----------------------:|-------------------:|--------------------------:|-----------------:|-----------------------:|------:|----------:|-------------------:|:-------------------------------------------------|:------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------|:-------------------------------------------------------|
| C02-P00   |               54.15737 |           11.44374 |                   5.05621 |          3.47997 |               42.00103 | 11207 |  22.41400 |           24.36203 | Multiple inclusion barriers                      | This group reports limited access, digital payment activity and phone protection.                                 | Digital Safety 53.26 / Financial Access 40.22          | Assisted access and private screen-lock guidance       |
| C02-P01   |               68.58502 |           76.06862 |                  49.71083 |          7.40041 |               55.13150 | 10317 |  20.63400 |           20.21145 | Financially active with limited phone protection | This group uses financial services but reports fewer phone protection practices.                                  | Digital Safety 49.33 / Digital Connectivity 10.51      | Protect devices while retaining usable channels        |
| C02-P02   |               89.47487 |           15.10889 |                   8.59878 |         93.41060 |               47.75758 | 10699 |  21.39800 |           22.07504 | Connected with limited financial access and use  | Phone connectivity and protection are common in this group, while account access and digital use are less common. | Financial Access 36.55 / Digital Financial Usage 30.60 | Explore suitable accounts and relevant payment options |
| C02-P03   |               94.67195 |           84.84559 |                  73.03735 |         96.86674 |               62.21163 | 17777 |  35.55400 |           33.35148 | Broad digital participation                      | This group reports broad participation across all five dimensions. Individual support needs can still vary.       |                                                        | Check for personal shortfalls and preferences          |

## Profile membership by split

| row_0       |   C02-P00 |   C02-P01 |   C02-P02 |   C02-P03 |
|:------------|----------:|----------:|----------:|----------:|
| test        |      1848 |      1739 |      1793 |      3145 |
| development |     11207 |     10317 |     10699 |     17777 |

## Exact explanation checks by ordered pair

|   assigned |   alternative |         n |   checked |   max_error |   max_base_error |
|-----------:|--------------:|----------:|----------:|------------:|-----------------:|
|  0.000e+00 |     1.000e+00 | 8.835e+03 | 2.600e+01 |   2.220e-16 |        1.110e-16 |
|  0.000e+00 |     2.000e+00 | 2.372e+03 | 2.600e+01 |   2.220e-16 |        2.776e-16 |
|  1.000e+00 |     0.000e+00 | 6.574e+03 | 2.600e+01 |   3.053e-16 |        1.110e-16 |
|  1.000e+00 |     2.000e+00 | 1.520e+02 | 2.600e+01 |   1.249e-16 |        0.000e+00 |
|  1.000e+00 |     3.000e+00 | 3.591e+03 | 2.600e+01 |   2.220e-16 |        1.110e-16 |
|  2.000e+00 |     0.000e+00 | 6.405e+03 | 2.600e+01 |   2.498e-16 |        2.776e-16 |
|  2.000e+00 |     1.000e+00 | 2.040e+02 | 2.600e+01 |   2.220e-16 |        0.000e+00 |
|  2.000e+00 |     3.000e+00 | 4.090e+03 | 2.600e+01 |   3.331e-16 |        3.886e-16 |
|  3.000e+00 |     1.000e+00 | 9.077e+03 | 2.600e+01 |   2.220e-16 |        1.110e-16 |
|  3.000e+00 |     2.000e+00 | 8.700e+03 | 2.500e+01 |   2.220e-16 |        3.886e-16 |

## Mean absolute contributions in squared distance units

| Row   |   Digital Connectivity |   Financial Access |   Digital Financial Usage |   Digital Safety |   Financial Resilience |
|:-------------|-----------------------:|-------------------:|--------------------------:|-----------------:|-----------------------:|
| Overall      |                0.09444 |            0.21638 |                   0.23492 |          0.32024 |                0.04336 |
| C02-P00      |                0.12389 |            0.39117 |                   0.25276 |          0.19537 |                0.04970 |
| C02-P01      |                0.10180 |            0.17977 |                   0.18997 |          0.28357 |                0.04382 |
| C02-P02      |                0.10325 |            0.12015 |                   0.13856 |          0.40543 |                0.03702 |
| C02-P03      |                0.06629 |            0.18537 |                   0.30774 |          0.36896 |                0.04290 |

## Observed responses by split

| split       |    0 |    1 |
|:------------|-----:|-----:|
| development | 9463 | 8519 |
| test        | 1610 | 1417 |

## Profile performance

| model    | split   |   accuracy |   balanced |   macro_f1 |   precision |   recall |
|:---------|:--------|-----------:|-----------:|-----------:|------------:|---------:|
| logistic | CV mean |   0.999480 |   0.999482 |   0.999449 |    0.999417 | 0.999482 |
| logistic | CV SD   |   0.000295 |   0.000309 |   0.000317 |    0.000324 | 0.000309 |
| forest   | CV mean |   0.999120 |   0.999064 |   0.999081 |    0.999099 | 0.999064 |
| forest   | CV SD   |   0.000311 |   0.000317 |   0.000322 |    0.000344 | 0.000317 |
| boosting | CV mean |   0.998860 |   0.998767 |   0.998792 |    0.998818 | 0.998767 |
| boosting | CV SD   |   0.000152 |   0.000153 |   0.000138 |    0.000157 | 0.000153 |
| mlp      | CV mean |   0.998380 |   0.998229 |   0.998230 |    0.998232 | 0.998229 |
| mlp      | CV SD   |   0.000563 |   0.000599 |   0.000621 |    0.000660 | 0.000599 |
| logistic | test    |   0.999648 |   0.999697 |   0.999642 |    0.999586 | 0.999697 |
| forest   | test    |   0.998944 |   0.998856 |   0.998888 |    0.998920 | 0.998856 |
| boosting | test    |   0.999179 |   0.999079 |   0.999137 |    0.999195 | 0.999079 |
| mlp      | test    |   0.999531 |   0.999553 |   0.999530 |    0.999507 | 0.999553 |

## Assistance performance

| model          | split       |   accuracy |   balanced |   macro_f1 |   precision |   recall |    brier |   roc_auc |   average_precision |   pr_auc |      ece |
|:---------------|:------------|-----------:|-----------:|-----------:|------------:|---------:|---------:|----------:|--------------------:|---------:|---------:|
| short_prior    | CV mean     |   0.526248 |   0.500000 |   0.344799 |    0.000000 | 0.000000 | 0.249311 |  0.500000 |            0.473752 | 0.736876 | 0.000108 |
| short_prior    | CV SD       |   0.000116 |   0.000000 |   0.000050 |    0.000000 | 0.000000 | 0.000006 |  0.000000 |            0.000116 | 0.000058 | 0.000079 |
| short_logistic | CV mean     |   0.626293 |   0.618183 |   0.612725 |    0.647570 | 0.463671 | 0.232025 |  0.637360 |            0.577138 | 0.649308 | 0.014289 |
| short_logistic | CV SD       |   0.006409 |   0.006363 |   0.006565 |    0.011024 | 0.011327 | 0.001911 |  0.007590 |            0.007206 | 0.007551 | 0.005904 |
| short_forest   | CV mean     |   0.628962 |   0.622868 |   0.620529 |    0.636238 | 0.506751 | 0.231998 |  0.637407 |            0.577320 | 0.649341 | 0.013637 |
| short_forest   | CV SD       |   0.007265 |   0.007085 |   0.007057 |    0.011542 | 0.010716 | 0.001880 |  0.006980 |            0.006999 | 0.007154 | 0.003430 |
| short_boosting | CV mean     |   0.628962 |   0.622868 |   0.620529 |    0.636238 | 0.506751 | 0.232032 |  0.637188 |            0.577219 | 0.649226 | 0.012709 |
| short_boosting | CV SD       |   0.007265 |   0.007085 |   0.007057 |    0.011542 | 0.010716 | 0.001934 |  0.007603 |            0.007242 | 0.007487 | 0.003685 |
| short_mlp      | CV mean     |   0.627628 |   0.621225 |   0.618350 |    0.636541 | 0.499239 | 0.232596 |  0.632483 |            0.576190 | 0.646500 | 0.014304 |
| short_mlp      | CV SD       |   0.008767 |   0.009188 |   0.010232 |    0.011462 | 0.025826 | 0.002466 |  0.013945 |            0.008680 | 0.012261 | 0.007339 |
| rich_prior     | CV mean     |   0.526248 |   0.500000 |   0.344799 |    0.000000 | 0.000000 | 0.249311 |  0.500000 |            0.473752 | 0.736876 | 0.000108 |
| rich_prior     | CV SD       |   0.000116 |   0.000000 |   0.000050 |    0.000000 | 0.000000 | 0.000006 |  0.000000 |            0.000116 | 0.000058 | 0.000079 |
| rich_logistic  | CV mean     |   0.630074 |   0.624299 |   0.622343 |    0.635561 | 0.514264 | 0.229197 |  0.661014 |            0.629397 | 0.630460 | 0.014252 |
| rich_logistic  | CV SD       |   0.006979 |   0.006761 |   0.006691 |    0.011217 | 0.010270 | 0.002265 |  0.009490 |            0.012521 | 0.012800 | 0.002592 |
| rich_forest    | CV mean     |   0.629574 |   0.623536 |   0.621275 |    0.636639 | 0.508511 | 0.229876 |  0.657270 |            0.624935 | 0.626091 | 0.015428 |
| rich_forest    | CV SD       |   0.006804 |   0.006676 |   0.006704 |    0.010609 | 0.011051 | 0.002337 |  0.010382 |            0.012785 | 0.013113 | 0.002275 |
| rich_boosting  | CV mean     |   0.630241 |   0.624480 |   0.622539 |    0.635595 | 0.514732 | 0.229543 |  0.659359 |            0.627006 | 0.628374 | 0.016349 |
| rich_boosting  | CV SD       |   0.006154 |   0.006168 |   0.006328 |    0.008896 | 0.012287 | 0.001996 |  0.009417 |            0.011146 | 0.011532 | 0.003247 |
| rich_mlp       | CV mean     |   0.626182 |   0.620296 |   0.618161 |    0.631077 | 0.508160 | 0.230471 |  0.655418 |            0.624748 | 0.625698 | 0.019964 |
| rich_mlp       | CV SD       |   0.006316 |   0.006192 |   0.006201 |    0.009896 | 0.010208 | 0.003411 |  0.014937 |            0.019585 | 0.020012 | 0.003688 |
| rich_logistic  | test all    |   0.636604 |   0.629452 |   0.627975 |    0.637946 | 0.517290 | 0.228168 |  0.661036 |            0.625131 | 0.626474 | 0.012097 |
| rich_logistic  | test issued |   0.662872 |   0.613091 |   0.604810 |    0.669697 | 0.342636 | 0.222297 |  0.641149 |            0.556578 | 0.560869 | 0.014746 |
| prior          | test all    |   0.531880 |   0.500000 |   0.347207 |    0.000000 | 0.000000 | 0.249015 |  0.500000 |            0.468120 | 0.734060 | 0.005631 |

## Selective prediction conditional on issuance or indicated filter

| part   | policy     |   coverage |     n |   accuracy |   balanced |   macro_f1 |   precision |   recall |   brier |   roc_auc |   average_precision |   pr_auc |    ece |   prevalence |   mean_estimate |   tn |   fp |   fn |   tp |
|:-------|:-----------|-----------:|------:|-----------:|-----------:|-----------:|------------:|---------:|--------:|----------:|--------------------:|---------:|-------:|-------------:|----------------:|-----:|-----:|-----:|-----:|
| OOF    | all        |     1.0000 | 17982 |     0.6301 |     0.6243 |     0.6224 |      0.6354 |   0.5143 |  0.2292 |    0.6604 |              0.6290 |   0.6292 | 0.0054 |       0.4738 |          0.4738 | 6949 | 2514 | 4138 | 4381 |
| OOF    | band alone |     0.6819 | 12262 |     0.6638 |     0.6569 |     0.6556 |      0.6775 |   0.5426 |  0.2214 |    0.6805 |              0.6452 |   0.6457 | 0.0066 |       0.4698 |          0.4691 | 5013 | 1488 | 2635 | 3126 |
| OOF    | issued     |     0.5368 |  9653 |     0.6552 |     0.6067 |     0.5975 |      0.6542 |   0.3371 |  0.2245 |    0.6359 |              0.5593 |   0.5599 | 0.0104 |       0.4099 |          0.4084 | 4991 |  705 | 2623 | 1334 |
| test   | all        |     1.0000 |  3027 |     0.6366 |     0.6295 |     0.6280 |      0.6379 |   0.5173 |  0.2282 |    0.6610 |              0.6251 |   0.6265 | 0.0121 |       0.4681 |          0.4724 | 1194 |  416 |  684 |  733 |
| test   | issued     |     0.5223 |  1581 |     0.6629 |     0.6131 |     0.6048 |      0.6697 |   0.3426 |  0.2223 |    0.6411 |              0.5566 |   0.5609 | 0.0147 |       0.4080 |          0.4053 |  827 |  109 |  424 |  221 |

## Abstention reasons

| part   | reason         |    n |   fraction |
|:-------|:---------------|-----:|-----------:|
| OOF    | phone only     | 2609 |     0.1451 |
| OOF    | phone and band |  763 |     0.0424 |
| OOF    | band only      | 4957 |     0.2757 |
| OOF    | issued         | 9653 |     0.5368 |
| test   | phone only     |  445 |     0.1470 |
| test   | phone and band |  130 |     0.0429 |
| test   | band only      |  871 |     0.2877 |
| test   | issued         | 1581 |     0.5223 |

## Retention and performance by subgroup, excluding geographic detail in workbook

| task       | attribute   | group   |   original |   eligible |   retention |   test |   issued |   abstained |   coverage |   all_accuracy |   all_balanced |   issued_balanced |
|:-----------|:------------|:--------|-----------:|-----------:|------------:|-------:|---------:|------------:|-----------:|---------------:|---------------:|------------------:|
| profiling  | female      | 1       |      75580 |      30562 |      0.4044 |   4430 |     4430 |           0 |     1.0000 |         1.0000 |         1.0000 |            1.0000 |
| assistance | female      | 1       |      75580 |      12929 |      0.1711 |   1879 |      941 |         938 |     0.5008 |         0.6349 |         0.6358 |            0.6240 |
| profiling  | female      | 2       |      68510 |      27963 |      0.4082 |   4095 |     4095 |           0 |     1.0000 |         0.9993 |         0.9994 |            0.9994 |
| assistance | female      | 2       |      68510 |       8080 |      0.1179 |   1148 |      640 |         508 |     0.5575 |         0.6394 |         0.6157 |            0.5946 |
| profiling  | educ        | 1.0     |      38398 |      19335 |      0.5035 |   2773 |     2773 |           0 |     1.0000 |         0.9993 |         0.9990 |            0.9990 |
| assistance | educ        | 1.0     |      38398 |       9433 |      0.2457 |   1378 |      617 |         761 |     0.4478 |         0.6219 |         0.6164 |            0.6389 |
| profiling  | educ        | 2.0     |      74624 |      32280 |      0.4326 |   4706 |     4706 |           0 |     1.0000 |         0.9998 |         0.9999 |            0.9999 |
| assistance | educ        | 2.0     |      74624 |      10372 |      0.1390 |   1460 |      829 |         631 |     0.5678 |         0.6445 |         0.5828 |            0.5550 |
| profiling  | educ        | 3.0     |      30480 |       6735 |      0.2210 |   1029 |     1029 |           0 |     1.0000 |         1.0000 |         1.0000 |            1.0000 |
| assistance | educ        | 3.0     |      30480 |       1127 |      0.0370 |    178 |      130 |          48 |     0.7303 |         0.6854 |         0.5188 |            0.5197 |
| profiling  | educ        | missing |        588 |        175 |      0.2976 |     17 |       17 |           0 |     1.0000 |                |                |                   |
| assistance | educ        | missing |        588 |         77 |      0.1310 |     11 |        5 |           6 |     0.4545 |                |                |                   |
| profiling  | inc_q       | 1.0     |      23851 |       8246 |      0.3457 |   1193 |     1193 |           0 |     1.0000 |         0.9983 |         0.9979 |            0.9979 |
| assistance | inc_q       | 1.0     |      23851 |       4763 |      0.1997 |    685 |      302 |         383 |     0.4409 |         0.6321 |         0.6331 |            0.6046 |
| profiling  | inc_q       | 2.0     |      25615 |       9548 |      0.3728 |   1350 |     1350 |           0 |     1.0000 |         0.9993 |         0.9994 |            0.9994 |
| assistance | inc_q       | 2.0     |      25615 |       4465 |      0.1743 |    648 |      308 |         340 |     0.4753 |         0.6543 |         0.6550 |            0.6741 |
| profiling  | inc_q       | 3.0     |      27916 |      10963 |      0.3927 |   1644 |     1644 |           0 |     1.0000 |         1.0000 |         1.0000 |            1.0000 |
| assistance | inc_q       | 3.0     |      27916 |       4368 |      0.1565 |    649 |      352 |         297 |     0.5424 |         0.6240 |         0.6199 |            0.6139 |
| profiling  | inc_q       | 4.0     |      30139 |      12566 |      0.4169 |   1844 |     1844 |           0 |     1.0000 |         1.0000 |         1.0000 |            1.0000 |
| assistance | inc_q       | 4.0     |      30139 |       3934 |      0.1305 |    568 |      325 |         243 |     0.5722 |         0.6109 |         0.5946 |            0.5849 |
| profiling  | inc_q       | 5.0     |      35549 |      16518 |      0.4647 |   2394 |     2394 |           0 |     1.0000 |         1.0000 |         1.0000 |            1.0000 |
| assistance | inc_q       | 5.0     |      35549 |       3479 |      0.0979 |    477 |      294 |         183 |     0.6164 |         0.6667 |         0.6082 |            0.5692 |
| profiling  | inc_q       | missing |       1020 |        684 |      0.6706 |    100 |      100 |           0 |     1.0000 |         1.0000 |         1.0000 |            1.0000 |
| assistance | inc_q       | missing |       1020 |          0 |      0.0000 |      0 |        0 |           0 |            |                |                |                   |
| profiling  | urbanicity  | 1.0     |      79534 |      34431 |      0.4329 |   4937 |     4937 |           0 |     1.0000 |         0.9996 |         0.9996 |            0.9996 |
| assistance | urbanicity  | 1.0     |      79534 |      12812 |      0.1611 |   1819 |      922 |         897 |     0.5069 |         0.6223 |         0.6218 |            0.6157 |
| profiling  | urbanicity  | 2.0     |      62030 |      23918 |      0.3856 |   3562 |     3562 |           0 |     1.0000 |         0.9997 |         0.9998 |            0.9998 |
| assistance | urbanicity  | 2.0     |      62030 |       8158 |      0.1315 |   1203 |      656 |         547 |     0.5453 |         0.6575 |         0.6312 |            0.6022 |
| profiling  | urbanicity  | missing |       2526 |        176 |      0.0697 |     26 |       26 |           0 |     1.0000 |                |                |                   |
| assistance | urbanicity  | missing |       2526 |         39 |      0.0154 |      5 |        3 |           2 |     0.6000 |                |                |                   |
| profiling  | con1        | 1       |     129126 |      58525 |      0.4532 |   8525 |     8525 |           0 |     1.0000 |         0.9996 |         0.9997 |            0.9997 |
| assistance | con1        | 1       |     129126 |      17062 |      0.1321 |   2452 |     1581 |         871 |     0.6448 |         0.6293 |         0.5939 |            0.6131 |
| profiling  | con1        | 2       |      14862 |          0 |      0.0000 |      0 |        0 |           0 |            |                |                |                   |
| assistance | con1        | 2       |      14862 |       3947 |      0.2656 |    575 |        0 |         575 |     0.0000 |         0.6678 |         0.5405 |                   |
| profiling  | con1        | 3       |         41 |          0 |      0.0000 |      0 |        0 |           0 |            |                |                |                   |
| assistance | con1        | 3       |         41 |          0 |      0.0000 |      0 |        0 |           0 |            |                |                |                   |
| profiling  | con1        | 4       |         61 |          0 |      0.0000 |      0 |        0 |           0 |            |                |                |                   |
| assistance | con1        | 4       |         61 |          0 |      0.0000 |      0 |        0 |           0 |            |                |                |                   |
| profiling  | emp_in      | 1.0     |      83865 |      37798 |      0.4507 |   5541 |     5541 |           0 |     1.0000 |         0.9995 |         0.9996 |            0.9996 |
| assistance | emp_in      | 1.0     |      83865 |       9187 |      0.1095 |   1325 |      757 |         568 |     0.5713 |         0.6551 |         0.6280 |            0.5878 |
| profiling  | emp_in      | 2.0     |      56205 |      20727 |      0.3688 |   2984 |     2984 |           0 |     1.0000 |         1.0000 |         1.0000 |            1.0000 |
| assistance | emp_in      | 2.0     |      56205 |      11822 |      0.2103 |   1702 |      824 |         878 |     0.4841 |         0.6222 |         0.6248 |            0.6213 |
| profiling  | emp_in      | missing |       4020 |          0 |      0.0000 |      0 |        0 |           0 |            |                |                |                   |
| assistance | emp_in      | missing |       4020 |          0 |      0.0000 |      0 |        0 |           0 |            |                |                |                   |
| profiling  | age         | 25–34   |      29544 |      15812 |      0.5352 |   2293 |     2293 |           0 |     1.0000 |         1.0000 |         1.0000 |            1.0000 |
| assistance | age         | 25–34   |      29544 |       3638 |      0.1231 |    522 |      295 |         227 |     0.5651 |         0.6341 |         0.5896 |            0.5728 |
| profiling  | age         | 35–44   |      26813 |      12247 |      0.4568 |   1756 |     1756 |           0 |     1.0000 |         1.0000 |         1.0000 |            1.0000 |
| assistance | age         | 35–44   |      26813 |       3478 |      0.1297 |    503 |      314 |         189 |     0.6243 |         0.6461 |         0.6076 |            0.5743 |
| profiling  | age         | 45–54   |      21460 |       7857 |      0.3661 |   1151 |     1151 |           0 |     1.0000 |         0.9991 |         0.9994 |            0.9994 |
| assistance | age         | 45–54   |      21460 |       2980 |      0.1389 |    418 |      208 |         210 |     0.4976 |         0.6531 |         0.6459 |            0.6469 |
| profiling  | age         | 55–64   |      18788 |       5364 |      0.2855 |    724 |      724 |           0 |     1.0000 |         0.9986 |         0.9985 |            0.9985 |
| assistance | age         | 55–64   |      18788 |       2797 |      0.1489 |    397 |      172 |         225 |     0.4332 |         0.6096 |         0.6142 |            0.6291 |
| profiling  | age         | 65+     |      22233 |       3704 |      0.1666 |    549 |      549 |           0 |     1.0000 |         1.0000 |         1.0000 |            1.0000 |
| assistance | age         | 65+     |      22233 |       2935 |      0.1320 |    413 |      156 |         257 |     0.3777 |         0.6659 |         0.5793 |            0.5824 |
| profiling  | age         | ≤24     |      25252 |      13541 |      0.5362 |   2052 |     2052 |           0 |     1.0000 |         0.9995 |         0.9990 |            0.9990 |
| assistance | age         | ≤24     |      25252 |       5181 |      0.2052 |    774 |      436 |         338 |     0.5633 |         0.6214 |         0.5677 |            0.5418 |
| profiling  | total       | All     |     144090 |      58525 |      0.4062 |   8525 |     8525 |           0 |     1.0000 |         0.9996 |         0.9997 |            0.9997 |
| assistance | total       | All     |     144090 |      21009 |      0.1458 |   3027 |     1581 |        1446 |     0.5223 |         0.6366 |         0.6295 |            0.6131 |
