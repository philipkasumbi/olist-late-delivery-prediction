# Predicting Late Deliveries on the Olist Marketplace: Findings

## 1\. Executive summary

**Question.** Can order information known at the moment of purchase identify orders that will arrive after their promised delivery date, so the business can act before the delay happens?

**Answer.** Partly. The model ranks orders by risk better than chance, but the alert threshold chosen in validation failed on the test period, so the model is **not ready for operational use**.

* 96,470 delivered orders were split by time: 77,867 for training (September 2016 to May 2018) and 18,603 for a locked test set (June to August 2018).
* Two models were compared with five time-ordered validation folds: logistic regression and a regularized gradient-boosting model. They were statistically tied (mean AP-to-late-rate ratio 1.716 against 1.740).
* On the locked test set the gradient-boosting model had an average precision (AP) of 0.0545, about **1.5 times** the no-skill level of 0.0361. The ranking carries modest information.
* At the validation threshold, however, the model flagged **67%** of test orders and reached only **3.9% precision** against a test late rate of 3.6%. A fixed probability threshold did not transfer.
* A likely contributor is a shift in the inputs: orders promised in under 10 days rose from 0.5% of training orders to 12.4% of test orders, and the model had seen almost none of them.

**Recommendation.** Do not deploy. The next steps are better features, recalibration on recent data, and choosing the alert level by a flag budget (for example, the top X% of orders by risk) instead of a fixed probability.

## 2\. Business problem and metric

The intended action is to upgrade a flagged order to expedited shipping at the company's expense, before the delay occurs.

* **False positive:** the premium shipping fee paid for an order that would have arrived on time anyway.
* **False negative:** a late order that was not rescued. Lost customer trust is an assumption here and was not tested.

Because wrong flags cost money, the evaluation target is the **best precision subject to a minimum recall X**, with X to be confirmed with the business. Accuracy is not used: only about 7% of orders are late, so a model that always says "on time" is about 93% accurate and catches nothing.

## 3\. Data and scope

**Source.** Olist Brazilian E-Commerce Public Dataset (Kaggle, CC BY-NC-SA 4.0), 99,441 orders from 2016 to 2018.

**Unit of analysis.** One order.

**Target.** `is\_late` is 1 if the arrival day is later than the promised day, and 0 otherwise. An arrival on the promised day counts as on time, because the customer was promised a date, not a time.

**Scope.** 96,470 orders have a labelable outcome: delivered orders with a recorded arrival date. The other 2,971 were excluded and every count was reconciled:

|Group|Orders|Reason|
|-|-:|-|
|Canceled|625|Out of scope: the order never became a delivery|
|Unavailable|609|Out of scope: approved, then failed before delivery|
|Shipped, invoiced, processing, approved, created|1,729|Outcome not yet observed|
|Delivered with no arrival date|8|Contradictory record|

**Features.** All eight are known at purchase time:

|Feature|Description|
|-|-|
|`promised\_days`|Promised delivery date minus purchase date, in days|
|`n\_items`|Number of items in the order|
|`n\_sellers`|Number of distinct sellers in the order|
|`total\_freight`|Sum of freight charges|
|`total\_price`|Sum of item prices|
|`total\_weight\_g`|Sum of product weights (NaN when any weight is missing or zero; 22 orders)|
|`dist`|Farthest seller-to-customer straight-line distance in km, from zip-code coordinates (NaN for 480 orders); called `dist` in the notebooks|
|`weight\_missing`|True when any item in the order has an unknown weight|

Columns that only exist after purchase (approval time, carrier date, delivery date, order status) were excluded because they would leak the outcome.

**Data quality decisions.** Several steps were taken to avoid silent errors: item-level data was aggregated to one row per order before joining (a plain join inflated 96,470 orders to 110,189 rows); zip codes were padded to five characters; geolocation was reduced to one median coordinate per zip; seven zips with coordinates outside Brazil were set to missing; product weights of 0 g were treated as missing.

## 4\. Exploratory findings

All late rates below are compared with the overall late rate of 6.8% (96,470 orders).

* **Lateness varies strongly by month.** Monthly late rates ranged from about 1% to 19%: about 3% for most of mid-2017, 12.4% in November 2017, 14.1% in February 2018, 19.0% in March 2018 and 1.2% in June 2018. The platform also grew quickly, from 265 orders in October 2016 to roughly 6,000 to 7,000 per month in 2018.
* **Distance is the strongest single signal.** The late rate rose at every step across five equal-sized bins, from 4.6% (under 118 km) to 9.7% (over 877 km).
* **Freight shows a steady climb** from about 4.4% in the lowest fifth to about 8.1% in the highest. Price is weaker (5.9% to 7.5%) and weight zigzags between 6.1% and 7.5%.
* **Promised delivery time showed a non-linear relationship with lateness. Orders with promised delivery times of up to 10 days had a late rate of 10.4%, while those with promises of 40 days or more had a much lower rate of 2.25%. Late rates for the intermediate groups were closer to the overall average of 6.8%.**
* **Item and seller counts are weak signals.** Single-item orders were late 6.9% of the time and multi-item orders about 5%. Orders with two or more sellers were late about 1% of the time, but that rests on roughly 13 late orders and may overlap with item count.
* **No feature pair is a near-copy.** Spearman correlations: distance and freight 0.59, price and weight 0.54, weight and freight 0.49, price and freight 0.47, distance and price 0.11, distance and weight 0.03.

These are associations, not causes. The exploration used all 96,470 labelable orders, including the test period. No feature was dropped based on it, so the risk is small, but the test set was not strictly unseen during exploration.

## 5\. Modeling and validation

**Split.** Training before 2018-06-01 (7.5% late) and a locked test set from 2018-06-01 (3.6% late). The test set was reserved for final model evaluation and was not used for model selection or threshold tuning. However, the exploratory analysis included the test period, so it was not completely untouched during the overall analysis.

**Validation.** Five expanding-window time-ordered folds inside the training set. All learned preprocessing (median imputation, scaling) lived inside the model pipeline, so each fold learned it from its own training part only.

**Metric.** Average precision (AP) divided by the late rate of the same validation block. This ratio is 1 for a model with no skill, which makes folds with very different late rates (3.4% to 17.4%) comparable.

|Fold|Logistic regression|Gradient boosting|
|-|-:|-:|
|1|1.881|1.743|
|2|1.482|1.386|
|3|1.274|1.472|
|4|1.426|1.529|
|5|2.518|2.571|
|**Mean**|**1.716**|**1.740**|

The boosting model used `max\_depth=3`, `learning\_rate=0.05`, `min\_samples\_leaf=20`, `early\_stopping=False` and `random\_state=42`. The unregularized default scored 1.59.

**Model comparison.** The mean paired difference (boosting minus logistic regression) was +0.024, with a sample standard deviation of about 0.140 and a standard error of about 0.062. The gap is well inside two standard errors (about 0.125), so the models are tied. Gradient boosting was carried forward because of its later-fold performance and its ability to capture non-linear patterns such as the promised-days shape. In the logistic regression, distance had the largest positive standardized coefficient (+0.469) and promised days the largest negative one (-0.457). These describe associations within the fitted model and are not causal effects.

**Threshold selection.** Out-of-fold probabilities were pooled (64,885 orders, 8.3% late):

|Target recall|Precision|Threshold|
|-|-:|-:|
|30%|12.68%|0.0727|
|50%|13.30%|0.0584|
|70%|11.21%|0.0441|

The extra alerts needed to move from 30% to 50% recall had a marginal precision of 14.35%, above the 8.3% no-skill level. Moving from 50% to 70% added alerts with 8.05% precision, slightly below it. A **50% recall floor** was therefore proposed, subject to business confirmation.

## 6\. Test results

The model was refit on the full training set and scored once on the locked test set with the 50%-recall threshold (0.05844). Nothing was adjusted afterwards.

|Metric|Result|
|-|-:|
|Average precision|0.0545|
|No-skill AP (test late rate)|0.0361|
|AP ratio|1.51|
|Precision at threshold|3.88%|
|Recall at threshold|72.17%|
|Orders flagged|67.18%|

The ranking held up: the AP ratio of 1.51 is in line with validation. The threshold did not. It flagged 67% of test orders, against 31% of validation orders at the same threshold, and precision was only 1.07 times the test late rate.

## 7\. Why the threshold failed

Two separate issues were found.

**Calibration moved with the period.** Mean predicted probability was 5.6% in validation (actual late rate 8.3%, underprediction) and 9.2% on test (actual 3.6%, overprediction). The model has no consistent bias. The opposite directions of average prediction bias across validation and testing suggest that probability behaviour changed between the two periods. This contributed to the failure of the validation-selected threshold on the test set. On test, actual late rates still rose from 0.32% in the lowest-risk tenth to 6.67% in the highest, about 20-fold, so the ordering carries information even though the probabilities are too high.

**The inputs shifted.** A post-hoc comparison of promised days showed:

* Orders promised in under 20 days were 22.3% of training orders and 46.4% of test orders.
* Orders promised in under 10 days rose from 0.54% to 12.37% of orders.
* In that under-10-day group the late rate rose from 8.0% to 13.5%, while late rates in every other promised-days group were lower in the test period.

The model learned that short promises are risky from very few examples, so it gave a large part of the test set high probabilities. Test means also differed for promised days (25.1 to 21.4), weight (2,464 to 2,066 g) and freight (22.3 to 24.9). The monthly picture shows the shift continuing inside the test period:

|Test month|Actual late rate|Mean predicted probability|Orders flagged|
|-|-:|-:|-:|
|June 2018|1.16%|6.26%|49.0%|
|July 2018|3.38%|10.45%|75.0%|
|August 2018|6.19%|10.76%|77.0%|

This analysis is descriptive. It points to the shift but does not prove it is the cause.

**Post-hoc diagnostic.** Flagging the top 31% of test orders by risk (5,772 orders, matching the validation flag rate) gave 4.18% precision and 35.9% recall. It is a diagnostic only and was not used to replace the threshold. It shows that even a matched alert volume delivered little lift over the 3.6% base rate.

## 8\. Limitations

1. **Shift and base rate:** the test late rate (3.6%) was much lower than the pooled validation rate (8.3%), and the input mix changed.
2. **Undelivered orders:** orders without an observed outcome were excluded and are concentrated in the latest months, so the test late rate may be understated.
3. **Excluded populations:** canceled and unavailable orders are missing from training, so the model has never seen failed orders.
4. **Threshold method:** the threshold came from pooled folds with different base rates and was applied to a model trained on more data.
5. **Few folds and a short test period:** five validation folds and three test months.
6. **Coarse operating-point search:** only three recall targets were examined.
7. **Distance is approximate:** a straight line between zip-code areas, not a road route, and missing for 480 orders.
8. **Associations only:** none of the feature relationships is shown to be causal.
9. **Untested cost assumption:** the cost of a missed late order (lost trust) was assumed and not measured.
10. **Exploration used all data:** the exploratory analysis included the test period.

## 9\. Recommendations and further work

1. **Do not deploy** this model or its fixed threshold.
2. **Set the alert level by a flag budget** (the top X% of orders by risk each period) instead of a fixed probability, since the ranking is more stable than the probabilities.
3. **Recalibrate on recent data** with a chronological validation scheme, and monitor the flag rate and the input distributions (especially promised days) over time.
4. **Look for stronger signals:** features from seller and carrier history built only from past orders, regional and calendar effects, and a closer study of the months with extreme late rates.
5. **Measure the real costs** of expedited shipping and of a late delivery, then set the recall floor from them.
6. **Analyze the errors and feature importance** of the final model (not yet done).

