# Order Delivery Lateness Prediction — Experiment Log

## 1. Project Overview

**Objective:** Build a machine learning model to identify orders that are likely to arrive later than their promised delivery dates.

**Target variable:** `is_late`
- `1` — Order delivered late.
- `0` — Order delivered on time.

**Evaluation approach:**
- Chronological training and test split.
- Five-fold expanding-window `TimeSeriesSplit` cross-validation.
- Average Precision (AP) used as the primary ranking metric because late deliveries are relatively uncommon.
- AP compared against the late-order rate to measure improvement over random ranking.

**Features used:**
- `promised_days`
- `n_items`
- `n_sellers`
- `total_freight`
- `total_price`
- `total_weight_g`
- `dist`
- `weight_missing`

**Training late-order rate:** Approximately 7.5%.

**Pooled validation late-order rate:** 8.3%.

**Test late-order rate:** 3.612%.

---

## 2. Baseline

The baseline model predicts every order as on time.

- Expected accuracy: approximately 92.5%.
- Recall: 0%.
- Precision: Undefined because no orders are flagged as late.

This demonstrates why accuracy alone is unsuitable for evaluating this imbalanced classification problem.

## 3. Logistic Regression Experiment

**Model:** Logistic Regression

**Preprocessing pipeline:**
1. `SimpleImputer(strategy='median')` — handles missing values.
2. `StandardScaler()` — standardises feature values.
3. `LogisticRegression()` — performs binary classification.

**Cross-validation:** Five chronological folds using expanding-window `TimeSeriesSplit`.

**Fold Average Precision / late-rate ratios:**

| Fold | AP / Late-rate ratio |
|---|---:|
| 1 | 1.881 |
| 2 | 1.482 |
| 3 | 1.274 |
| 4 | 1.426 |
| 5 | 2.518 |

**Mean ratio:** Approximately 1.71.

**Interpretation:**

Logistic Regression achieved an average ranking performance approximately 1.71 times the random-ranking baseline. Performance varied across the five chronological validation folds, indicating that predictive performance was not consistent throughout the training period.

## 4. HistGradientBoosting Experiments

HistGradientBoosting was tested as an alternative to Logistic Regression because tree-based models can capture nonlinear relationships between features and delivery lateness.

### 4.1 Default Configuration

**Model:** `HistGradientBoostingClassifier(random_state=42)`

| Fold | AP / Late-rate ratio |
|---|---:|
| 1 | 1.510 |
| 2 | 1.240 |
| 3 | 1.463 |
| 4 | 1.513 |
| 5 | 2.219 |

**Mean ratio:** Approximately 1.59.

### 4.2 Tuned Configuration

The following settings were tested:

- `random_state=42`
- `early_stopping=False`
- `max_depth=3`
- `learning_rate=0.05`

| Fold | AP / Late-rate ratio |
|---|---:|
| 1 | 1.743 |
| 2 | 1.386 |
| 3 | 1.472 |
| 4 | 1.529 |
| 5 | 2.571 |

**Mean ratio:** 1.7402.

### 4.3 Testing Minimum Samples per Leaf

The minimum samples per leaf was increased to 50 while retaining the other tuned settings.

**Configuration:** `min_samples_leaf=50`

| Fold | AP / Late-rate ratio |
|---|---:|
| 1 | 1.698 |
| 2 | 1.383 |
| 3 | 1.462 |
| 4 | 1.533 |
| 5 | 2.561 |

**Mean ratio:** 1.727.

### 4.4 Selected Configuration

The configuration selected for further evaluation was:

`HistGradientBoostingClassifier(random_state=42, early_stopping=False, max_depth=3, learning_rate=0.05, min_samples_leaf=20)`

It achieved a mean AP / late-rate ratio of **1.7402**, slightly higher than the alternative with 50 minimum samples per leaf.

This configuration was carried forward for the paired comparison and final evaluation.

## 5. Statistical Comparison: Logistic Regression vs HistGradientBoosting

Both models were evaluated using the same five chronological validation folds.

### 5.1 Paired Fold Differences

Differences were calculated as:

HistGradientBoosting ratio − Logistic Regression ratio.

| Fold | Logistic Regression | HistGradientBoosting | Difference |
|---|---:|---:|---:|
| 1 | 1.881 | 1.743 | -0.138 |
| 2 | 1.482 | 1.386 | -0.096 |
| 3 | 1.274 | 1.472 | +0.198 |
| 4 | 1.426 | 1.529 | +0.103 |
| 5 | 2.518 | 2.571 | +0.053 |

### 5.2 Statistical Summary

- Mean paired difference: **+0.024**
- Sample standard deviation: **0.125**
- Standard error: **0.056**
- Two standard errors: **0.112**

The mean difference of 0.024 is smaller than two standard errors (0.112).

### 5.3 Interpretation and Model Selection

The comparison does not provide convincing evidence that either model consistently outperforms the other. Their performance is therefore treated as statistically inconclusive rather than declaring a clear winner.

HistGradientBoosting was selected for further evaluation because:

- It achieved a slightly higher mean validation ratio.
- It performed better in the final three validation folds.
- It can capture nonlinear relationships between features and delivery lateness.

The selection was based on these practical considerations, not on a statistically established improvement over Logistic Regression.

## 6. Precision-Recall Analysis

After selecting HistGradientBoosting, out-of-fold predicted probabilities were collected across all five chronological validation folds.

The pooled validation dataset contained **64,885 orders**, with an overall late-order rate of **8.3%**.

Average Precision (AP) was used to evaluate ranking performance across different classification thresholds.

Precision-recall analysis was then used to investigate three possible minimum recall targets: 30%, 50%, and 70%.

### 6.1 Validation Operating Points

| Target Recall | Actual Recall | Precision | Precision / Baseline | Threshold |
|---|---:|---:|---:|---:|
| 30% | 30.01% | 12.68% | 1.535× | 0.072741 |
| 50% | 50.00% | 13.30% | 1.611× | 0.058440 |
| 70% | 70.01% | 11.21% | 1.358× | 0.044066 |

The baseline precision was the pooled validation late-order rate of **8.3%**.

### 6.2 Interpretation
The results show that increasing recall from 30% to 50% also increased precision from 12.68% to 13.30%.

However, increasing recall further to 70% reduced precision to 11.21%.

This indicates that capturing a larger proportion of late orders requires flagging more orders, including an increasing number of orders that are actually on time.

The 50% recall operating point achieved the highest precision among the three evaluated targets.

## 7. Marginal Precision Analysis

Marginal precision measures the proportion of additional flagged orders that are genuinely late when moving from one recall target to another.

It helps determine whether increasing recall produces useful additional alerts.

### 7.1 Increasing Recall from 30% to 50%

- Additional proportion of actual late orders detected: 20 percentage points.
- Marginal precision: **14.35%**.
- Validation baseline late-order rate: **8.3%**.

The additional alerts generated when moving from 30% to 50% recall had a precision of 14.35%, which is above the baseline. This suggests that these additional alerts contain useful predictive information.

### 7.2 Increasing Recall from 50% to 70%

- Additional proportion of actual late orders detected: 20 percentage points.
- Marginal precision: **8.05%**.
- Validation baseline late-order rate: **8.3%**.

The additional alerts generated when moving from 50% to 70% recall had a precision of 8.05%, slightly below the baseline.

This suggests that the additional alerts in this range provide little improvement over random selection.

### 7.3 Threshold Decision

A **50% minimum recall floor** was proposed for business consideration.

The reasoning was:

- Moving from 30% to 50% recall generates additional alerts with 14.35% marginal precision, above baseline.
- Moving from 50% to 70% recall generates additional alerts with 8.05% marginal precision, below baseline.

The 50% recall target therefore represents a reasonable proposed balance between detecting late orders and avoiding excessive false alerts.

This is a proposed operating point, not a confirmed business optimum. The final choice depends on the business's tolerance for missed late deliveries and the cost of investigating false alerts.

## 8. Final Model Training

After completing model selection and validation, the selected HistGradientBoosting configuration was fitted on the complete training dataset.

**Final model configuration:**

`HistGradientBoostingClassifier(random_state=42, early_stopping=False, max_depth=3, learning_rate=0.05, min_samples_leaf=20)`

The model was trained using all available training observations and then used to generate predicted probabilities for the test dataset.

**Selected decision threshold:** `0.05844`

This threshold was selected from the pooled out-of-fold validation predictions to target approximately 50% recall.

The test dataset was reserved for final evaluation and was not used to select or tune the model or threshold.

---

## 9. Final Test Evaluation

The selected model was evaluated on the untouched test dataset.

### 9.1 Test Results

| Metric | Result |
|---|---:|
| Average Precision (AP) | 0.054466 |
| Test late-order rate | 3.612% |
| AP / late-rate ratio | 1.507× |
| Precision at threshold 0.05844 | 3.881% |
| Recall at threshold 0.05844 | 72.1726% |
| Percentage of orders flagged | 67.182% |

### 9.2 Interpretation

The test AP was 0.054466, compared with a random-ranking baseline of 0.03612. This gives an AP ratio of approximately 1.51, indicating that the model retained modest ranking ability on unseen data.

However, performance at the selected decision threshold was disappointing.

The model flagged 67.182% of test orders, while only 3.612% of test orders were actually late. Precision was just 3.881%, approximately 1.07 times the test late-order rate.

Although recall reached 72.17%, this came at the cost of flagging a very large proportion of orders.

The validation threshold did not transfer well to the test dataset. The model's ranking ability was better than random, but the selected threshold produced an impractically high alert volume and weak precision.

## 10. Calibration and Prediction Distribution Shift

Following the test evaluation, I investigated why the selected validation threshold produced a much higher alert rate on the test dataset.

### 10.1 Predicted Probability Distribution

The average predicted probabilities differed between validation and test:

| Statistic | Validation | Test |
|---|---:|---:|
| Mean predicted probability | 5.615% | 9.185% |
| Median predicted probability | 4.51% | 7.77% |
| 75th percentile | 6.461% | 12.55% |
| Flag rate at threshold 0.05844 | 31.026% | 67.182% |

Test probabilities were noticeably higher than validation probabilities. Consequently, applying the same threshold resulted in more than twice the validation alert rate.

### 10.2 Feature Distribution Comparison

I compared selected feature distributions between training and test data to investigate possible differences in the underlying observations.

| Feature | Training Mean | Test Mean |
|---|---:|---:|
| promised_days | 25.074 | 21.437 |
| dist | 609.11 | 571.07 |
| total_price | 138.88 | 137.70 |
| total_freight | 22.29 | 24.87 |
| n_items | 1.144 | 1.135 |
| n_sellers | 1.013 | 1.018 |
| total_weight_g | 2,463.79 | 2,065.61 |

The test data showed differences in several feature distributions, particularly promised delivery days, freight and total weight.

These differences may have contributed to the change in predicted probabilities. However, summary statistics alone cannot establish the cause of the prediction shift.

### 10.3 Test Calibration Analysis

The test predictions were divided into ten approximately equal-sized probability groups using quantile binning (`pd.qcut`).

For each group, I calculated:
- Number of orders.
- Mean predicted probability.
- Actual late-order rate.

The results showed that predicted probabilities were generally higher than the observed late-order rates.

For example:

| Probability Group | Mean Predicted Probability | Actual Late Rate |
|---|---:|---:|
| Lowest-risk group | 2.7252% | 0.3214% |
| Highest-risk group | 20.7272% | 6.6667% |

This indicates that the model tended to overestimate the probability of lateness on the test dataset.

However, actual late-order rates increased from 0.32% in the lowest-risk group to 6.67% in the highest-risk group.

This approximately 20-fold difference suggests that the model retained useful ranking ability, even though its predicted probabilities were poorly calibrated.

### 10.4 Interpretation

Two separate issues were identified:

1. **Calibration:** Predicted probabilities were generally higher than the actual observed late-order rates.
2. **Ranking:** Higher predicted-risk groups still contained a greater proportion of genuinely late orders.

The test late-order rate was also lower than the pooled validation late-order rate (3.612% versus 8.3%). This difference in prevalence may have contributed to the calibration problem, although it does not by itself explain why test probabilities were higher.

The analysis therefore suggests that the model retained some ability to distinguish higher-risk orders, but its probability estimates and validation-derived threshold did not transfer reliably to the test period.


## 11. Post-hoc Top-31% Diagnostic

Following the test evaluation, I performed an additional diagnostic to investigate how the model would perform if it flagged approximately the same proportion of orders as it did on the validation dataset.

The validation alert rate at the selected threshold was 31.026%.

To reproduce approximately the same alert volume on the test dataset, I selected the 5,772 orders with the highest predicted probabilities, representing approximately 31.03% of test orders.

**Results:**

| Metric | Original Threshold | Top-31% Diagnostic |
|---|---:|---:|
| Orders flagged | 67.182% | 31.03% |
| Precision | 3.881% | 4.175% |
| Recall | 72.1726% | 35.863% |

### Interpretation

The top-31% diagnostic produced slightly higher precision than the original threshold, but recall decreased considerably.

This demonstrates the trade-off between alert volume and the proportion of actual late orders detected.

The diagnostic also showed that matching the validation alert volume did not restore the expected validation performance.

**Important:** This was a post-hoc diagnostic performed after observing test results. It was not used to select a new threshold or replace the original test evaluation.

---

## 12. Experimental Limitations

Several limitations should be considered when interpreting the results.

1. **Temporal distribution differences:** The test period had a substantially lower observed late-order rate than the pooled validation period. This difference may have affected probability calibration.

2. **Feature distribution differences:** Training and test data differed in several feature distributions. These differences may have contributed to the upward shift in test predictions, but their exact contribution has not been established.

3. **Undelivered orders:** Orders that had not yet been delivered may have been excluded from the dataset. Since the test period covers the latest months, this could mean some eventual late deliveries were not represented in the observed test late-order rate.

4. **Threshold transfer:** The decision threshold was selected using pooled out-of-fold predictions from five validation folds with different underlying late-order rates. It was then applied to a model trained on the complete training dataset. This difference may have contributed to the threshold's poor transfer.

5. **Limited threshold investigation:** Only three recall targets (30%, 50% and 70%) were initially examined. A finer recall grid would be needed to investigate other possible operating points.

6. **Limited validation sample of folds:** The model comparison used only five chronological folds. The observed differences should therefore be interpreted cautiously.


## 13. Overall Experimental Conclusions

The experiments demonstrated that machine learning can identify patterns associated with delivery lateness, although the model's performance varied between validation and test data.

### 13.1 Model Comparison

Logistic Regression and HistGradientBoosting achieved broadly comparable validation performance.

HistGradientBoosting achieved a slightly higher mean AP-to-late-rate ratio of 1.7402 compared with approximately 1.71 for Logistic Regression. However, the paired comparison did not establish a convincing performance difference.

HistGradientBoosting was selected for final evaluation because of its slightly higher mean score, stronger performance in later validation folds and ability to capture nonlinear relationships.

### 13.2 Ranking Performance

The selected model achieved a test AP of 0.054466, approximately 1.51 times the random-ranking baseline.

This indicates that the model retained modest ability to rank genuinely late orders above on-time orders on unseen data.

### 13.3 Decision Threshold Performance

The validation-derived threshold of 0.05844 did not transfer successfully to the test dataset.

Although test recall reached 72.17%, the model flagged 67.18% of all orders and achieved only 3.88% precision, slightly above the 3.612% test late-order baseline.

The proposed 50% recall operating point therefore could not be considered validated for deployment.

### 13.4 Calibration

Test calibration analysis showed that the model generally overestimated lateness probabilities.

Nevertheless, actual late-order rates increased across predicted-risk groups, indicating that some useful ranking information remained.

### 13.5 Final Assessment

The project demonstrated the importance of evaluating ranking performance, probability calibration and decision thresholds separately.

The selected model showed modest ranking ability on the test dataset, but its probability estimates and validation-derived threshold were not sufficiently reliable for practical alerting in their current form.

Further investigation of temporal distribution changes, probability calibration and threshold selection would be required before considering operational deployment.