# Predicting Late Order Deliveries Using Machine Learning
## 1. Executive Summary

This project investigated whether machine learning could identify orders at risk of arriving later than their promised delivery dates.

Logistic Regression and HistGradientBoosting were evaluated using chronological cross-validation. HistGradientBoosting was selected for final testing because it achieved a slightly higher mean validation score and could capture nonlinear relationships between features.

On the unseen test dataset, the selected model achieved an Average Precision (AP) of 0.0545, approximately 1.51 times the random-ranking baseline. This indicates modest ability to rank higher-risk orders above lower-risk orders.

However, the decision threshold selected during validation did not transfer successfully to the test period. Although recall reached 72.17%, the model flagged 67.18% of all test orders, with precision of only 3.88%.

The findings demonstrate some predictive ranking ability but also highlight significant challenges with probability calibration and threshold reliability.

## 2. Project Objective

The objective was to develop a binary classification model capable of identifying orders likely to arrive later than their promised delivery dates.

The target variable was `is_late`:

- `1`: Order delivered late.
- `0`: Order delivered on time.

The intention was to investigate whether order characteristics could provide useful signals for identifying potential delivery delays.

## 3. Data and Methodology

The modelling process used a chronological training and test split to preserve the temporal order of observations.

The training period covered September 2016 to May 2018, while the test period covered June to August 2018.

Eight features were used:

- `promised_days`
- `n_items`
- `n_sellers`
- `total_freight`
- `total_price`
- `total_weight_g`
- `dist`
- `weight_missing`

The training late-order rate was approximately 7.5%, while the pooled validation late-order rate was 8.3%.

### Model evaluation

Five-fold expanding-window `TimeSeriesSplit` cross-validation was used to evaluate model performance while respecting chronological order.

Average Precision (AP) was selected as the primary ranking metric because late deliveries were relatively uncommon.

For interpretation, AP was compared against the corresponding late-order rate. A ratio above 1 indicates better ranking performance than the random-ranking baseline.

Precision and recall were subsequently examined to investigate the practical trade-off involved in flagging orders as potentially late.

## 4. Model Development and Selection

Two classification algorithms were investigated:

- Logistic Regression
- HistGradientBoosting

Logistic Regression provided a baseline machine learning approach, while HistGradientBoosting was investigated because tree-based models can capture nonlinear relationships between features and the target.

### Cross-validation results

| Model | Mean AP / Late-rate Ratio |
|---|---:|
| Logistic Regression | Approximately 1.71 |
| HistGradientBoosting | 1.7402 |

HistGradientBoosting achieved a slightly higher mean validation ratio.

However, a paired comparison across the five validation folds produced:

- Mean difference: +0.024
- Standard error: approximately 0.056
- Two standard errors: approximately 0.112

The observed mean difference was smaller than two standard errors. Therefore, the comparison did not provide convincing evidence that either model consistently outperformed the other.

HistGradientBoosting was selected for final evaluation based on its slightly higher mean score, stronger performance in the final three validation folds, and ability to capture nonlinear relationships.

This selection should not be interpreted as proof of statistical superiority over Logistic Regression.

## 5. Validation and Decision Threshold Selection

After model selection, out-of-fold predicted probabilities from the five validation folds were pooled to investigate different operating points.

The pooled validation late-order rate was 8.3%.

Three recall targets were examined:

| Target Recall | Actual Recall | Precision | Precision / Baseline | Threshold |
|---|---:|---:|---:|---:|
| 30% | 30.01% | 12.68% | 1.535× | 0.072741 |
| 50% | 50.00% | 13.30% | 1.611× | 0.058440 |
| 70% | 70.01% | 11.21% | 1.358× | 0.044066 |

The 50% recall operating point achieved the highest precision among the three evaluated targets.

### Marginal precision analysis

The additional alerts generated when increasing recall from 30% to 50% had a marginal precision of 14.35%, above the 8.3% validation baseline.

However, increasing recall from 50% to 70% produced additional alerts with a marginal precision of only 8.05%, slightly below the baseline.

Based on these findings, a 50% minimum recall floor was proposed for business consideration.

This was a proposed operating point rather than a confirmed optimum. Its suitability would depend on the business's tolerance for missed late deliveries and the cost of investigating false alerts.

## 6. Final Test Evaluation

The selected HistGradientBoosting model was trained on the complete training dataset and evaluated on the untouched test dataset.

The decision threshold of 0.05844, selected using pooled out-of-fold validation predictions, was retained for this evaluation.

### Test results

| Metric | Result |
|---|---:|
| Average Precision | 0.054466 |
| Test late-order rate | 3.612% |
| AP / Late-rate Ratio | 1.507× |
| Precision | 3.881% |
| Recall | 72.1726% |
| Percentage of orders flagged | 67.182% |

### Interpretation

The test AP of 0.054466 was approximately 1.51 times the random-ranking baseline of 0.03612.

This indicates that the model retained modest ranking ability on unseen data.

However, the decision threshold produced an impractically high alert volume. Approximately 67.18% of test orders were flagged, while only 3.61% were actually late.

Precision was 3.88%, only slightly above the test late-order rate of 3.61%.

Although recall reached 72.17%, this came at the cost of flagging a very large proportion of orders.

Consequently, the validation-derived threshold did not transfer successfully to the test period.

The results highlight an important distinction: a model can retain ranking ability while still producing poor decisions at a particular threshold.

## 7. Calibration and Distribution Shift

Further investigation was conducted to understand why the test alert rate was substantially higher than the validation alert rate.

### Predicted probability distributions

| Statistic | Validation | Test |
|---|---:|---:|
| Mean predicted probability | 5.615% | 9.185% |
| Median predicted probability | 4.51% | 7.77% |
| 75th percentile | 6.461% | 12.55% |
| Flag rate at threshold 0.05844 | 31.026% | 67.182% |

Test probabilities were noticeably higher than validation probabilities.

This shift resulted in a much larger proportion of test orders exceeding the selected threshold.

### Calibration analysis

The test predictions were divided into ten approximately equal-sized probability groups.

The actual late-order rate increased from 0.3214% in the lowest-risk group to 6.6667% in the highest-risk group.

However, the corresponding mean predicted probabilities were 2.7252% and 20.7272%.

This indicates that the model generally overestimated the probability of lateness.

Despite this calibration problem, the increase in actual late-order rates across the risk groups suggests that the model retained some ability to distinguish higher-risk orders from lower-risk orders.

### Feature distribution differences

A comparison of training and test feature distributions revealed differences in several variables.

For example, mean promised delivery days decreased from 25.074 in training to 21.437 in test, while mean distance decreased from 609.11 to 571.07.

Other differences were observed in freight and total weight.

These shifts may have contributed to the change in predicted probabilities, although the available analysis does not establish their exact contribution.

The test late-order rate was also lower than the pooled validation late-order rate (3.612% compared with 8.3%). This difference in prevalence may have contributed to the calibration problem, but it does not by itself explain the upward shift in predicted probabilities.

## 8. Additional Test Diagnostic

A post-hoc diagnostic was conducted to investigate model performance when approximately the same proportion of orders was flagged as in validation.

The validation alert rate at the selected threshold was 31.026%.

The 5,772 highest-scoring test orders were therefore selected, representing approximately 31.03% of the test dataset.

| Metric | Original Threshold | Top-31% Diagnostic |
|---|---:|---:|
| Percentage flagged | 67.182% | 31.03% |
| Precision | 3.881% | 4.175% |
| Recall | 72.1726% | 35.863% |

The top-31% diagnostic produced slightly higher precision but substantially lower recall.

This illustrates the trade-off between alert volume and the proportion of actual late orders detected.

The diagnostic was conducted after observing the test results. It was not used to select a replacement threshold or change the original test evaluation.

## 9. Limitations

Several limitations should be considered when interpreting the findings.

1. **Temporal distribution differences:** The test period had a substantially lower observed late-order rate than the pooled validation period. This may have affected probability calibration and threshold performance.

2. **Feature distribution differences:** Training and test observations differed in several feature distributions. Their contribution to the prediction shift requires further investigation.

3. **Undelivered orders:** Orders that had not yet been delivered may have been excluded from the dataset. Since the test period covers the latest months, this could mean some eventual late deliveries were not represented in the observed late-order rate.

4. **Threshold transfer:** The threshold was selected using pooled out-of-fold predictions from validation folds with different underlying late-order rates, then applied to a model trained on the complete training dataset. This difference may have contributed to the poor threshold transfer.

5. **Limited operating-point investigation:** Only three recall targets were initially examined. A finer recall grid would be needed to investigate alternative operating points.

6. **Limited number of validation folds:** The paired model comparison was based on five chronological folds, so the observed performance differences should be interpreted cautiously.

## 10. Conclusion and Recommendations

The project demonstrated that machine learning can identify patterns associated with delivery lateness, but translating those patterns into reliable operational alerts remains challenging.

HistGradientBoosting achieved a test AP approximately 1.51 times the random-ranking baseline, indicating modest ranking ability on unseen data.

However, the validation-derived decision threshold produced a high alert volume and very low precision on the test dataset. The calibration analysis also showed that predicted probabilities were generally higher than observed late-order rates.

The model should therefore not be considered ready for operational deployment in its current form.

### Recommended further work
- Investigate temporal changes in the underlying data and late-order prevalence.
- Examine the effect of undelivered orders on the observed test late-order rate.
- Investigate probability calibration using an appropriate chronological validation strategy.
- Reassess decision thresholds using validation data and business-defined alert costs.
- Evaluate whether ranking performance remains consistent across different time periods.

Overall, the project provides evidence of modest predictive ranking ability while demonstrating that good cross-validation performance does not necessarily guarantee reliable threshold-based decisions on future data.