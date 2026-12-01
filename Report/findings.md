# Predicting Late Deliveries on the Olist Marketplace: Findings

## 1\. Executive summary

**Question.** Can order information known at the moment of purchase identify orders that will arrive after their promised delivery date, so the business can act before the delay happens?

**Answer.** Partly. The model ranks orders by risk better than chance, but the alert threshold chosen in validation failed on the test period, so the model is **not ready for operational use**.

* 96,470 delivered orders were split by time: 77,867 for training (September 2016 to May 2018) and 18,603 for a locked test set (June to August 2018).
* Two models were compared with five time-ordered validation folds: logistic regression and a regularized gradient-boosting model. They were statistically tied (mean AP-to-late-rate ratio 1.716 against 1.740).
* On the locked test set the gradient-boosting model had an average precision (AP) of 0.0545, about **1.5 times** the no-skill level of 0.0361. The ranking carries modest information.
* At the validation threshold, however, the model flagged **67%** of test orders and reached only **3.9% precision** against a test late rate of 3.6%. A fixed probability threshold did not transfer.
* A plausible contributor is a shift in the inputs: orders promised in 3 to 10 days rose from 1.3% of training orders to 15.6% of test orders, and these orders had the highest late rate in the test period (11.6%).
* An error analysis showed that the model misses late orders most often when the promised time is short: the 3-to-10-day group holds half of all late test orders but 74% of the missed ones.
* Permutation importance on the validation folds shows that the model relies mostly on distance, promised delivery days and freight; the other five features contribute very little.

**Recommendation.** Do not deploy. The next steps are better features, recalibration on recent data, and choosing the alert level by a flag budget (for example, the top X% of orders by risk) instead of a fixed probability.

## 2\. Business problem and metric

The intended action is to upgrade a flagged order to expedited shipping at the company's expense, before the delay occurs.

* **False positive:** the premium shipping fee paid for an order that would have arrived on time anyway.
* **False negative:** a late order that was not rescued. Lost customer trust is an assumption here and was not tested.

Because wrong flags cost money, the evaluation target is the **best precision subject to a minimum recall X**, with X to be confirmed with the business. Accuracy is not used: only about 7% of orders are late, so a model that always says "on time" is about 93% accurate and catches nothing.

## 3\. Data and scope

**Source.** Olist Brazilian E-Commerce Public Dataset (Kaggle, CC BY-NC-SA 4.0), 99,441 orders from 2016 to 2018.

**Unit of analysis.** One order.

**Target.** `is\\\_late` is 1 if the arrival day is later than the promised day, and 0 otherwise. An arrival on the promised day counts as on time, because the customer was promised a date, not a time.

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
|`promised\\\_days`|Promised delivery date minus purchase date, in days|
|`n\\\_items`|Number of items in the order|
|`n\\\_sellers`|Number of distinct sellers in the order|
|`total\\\_freight`|Sum of freight charges|
|`total\\\_price`|Sum of item prices|
|`total\\\_weight\\\_g`|Sum of product weights (NaN when any weight is missing or zero; 22 orders)|
|`dist`|Farthest seller-to-customer straight-line distance in km, from zip-code coordinates (NaN for 480 orders); called `dist` in the notebooks|
|`weight\\\_missing`|True when any item in the order has an unknown weight|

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

The boosting model used `max\\\_depth=3`, `learning\\\_rate=0.05`, `min\\\_samples\\\_leaf=20`, `early\\\_stopping=False` and `random\\\_state=42`. The unregularized default scored 1.59.

**Model comparison.** The mean paired difference (boosting minus logistic regression) was +0.024, with a sample standard deviation of about 0.140 and a standard error of about 0.062. The gap is well inside two standard errors (about 0.125), so the models are tied. Gradient boosting was carried forward because of its later-fold performance and its ability to capture non-linear patterns such as the promised-days shape. In the logistic regression, distance had the largest positive standardized coefficient (+0.469) and promised days the largest negative one (-0.457). These describe associations within the fitted model and are not causal effects.

**Threshold selection.** Out-of-fold probabilities were pooled (64,885 orders, 8.3% late):

|Target recall|Precision|Threshold|
|-|-:|-:|
|30%|12.68%|0.0727|
|50%|13.30%|0.0584|
|70%|11.21%|0.0441|

The extra alerts needed to move from 30% to 50% recall had a marginal precision of 14.35%, above the 8.3% no-skill level. Moving from 50% to 70% added alerts with 8.05% precision, slightly below it. A **50% recall floor** was therefore proposed, subject to business confirmation.



**Feature importance**



Permutation importance was computed on the validation part of each of the five time-ordered folds, using a fresh copy of the tuned gradient-boosting model fitted on that fold's training part. For each feature, its values were shuffled 10 times while the fitted model and the other features stayed unchanged, and importance is the resulting drop in average precision. The test set was not used.



Feature	Mean importance	Std. across folds

|Feature|Mean importance	|Std across folds|
|-|-|-|
|dist|0.0381|0.0211|
|promised\_days|0.0208|0.0164|
|total\_freight|0.0171|0.0128|
|n\_items|0.0018|0.0016|
|<br />total\_price|0.0017|0.0011|
|n\_sellers|0.0016|0.0006|
|total\_weight\_g|0.0011|0.0016|
|weight\_missing|0.0000|0.000|





Distance had the highest mean importance, followed by promised delivery days and total freight. The remaining features were far smaller (0.002 or less), and weight\_missing had zero importance in every fold, which is expected for a flag that is true for only about 22 orders (0.02%).



How far the ranking can be trusted:



The fold-to-fold standard deviation is 55% to 79% of the mean for the top three features, so their order relative to each other is not established. What is reasonably clear is that the three stand apart from the other five.

The four small non-zero importances (0.001 to 0.002) are too close to rank, and most are about the size of their own standard deviations.

Importance is measured in average precision, which scales with each fold's late rate (3.4% to 17.4%), and the training set grows from fold to fold. Both contribute to the spread across folds.

Correlated features share credit. Distance, freight, price and weight overlap (Spearman correlations of 0.47 to 0.59 among several pairs), so a low importance for price or weight does not mean they carry no information on their own.



The ranking agrees with the exploration (distance and freight showed the steepest late-rate gradients) and with the logistic regression coefficients (distance +0.469, promised days -0.457). These results describe the model's reliance on features, not causal effects. One untested hypothesis links this to the error analysis: a model that leans mostly on distance may under-score short-distance late orders, which are the ones it misses most.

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



## 8\. Error analysis

Error analysis was run on the held-out test set to investigate the characteristics of the orders the final model got wrong. It was performed after model selection and threshold selection, so it is a post-hoc diagnostic: it describes the final model's behaviour and was not used to change the model or the threshold. Any change prompted by these findings would have to be evaluated on a new time period, because the test set can no longer be treated as unseen for that purpose.

The analysis covers two comparisons (false positives against true negatives, and false negatives against true positives) and the model's performance across groups of promised delivery time.

### Confusion counts at the selected threshold (0.05844)

The test set contains 18,603 orders, of which 672 (3.61%) were late. The confusion matrix at the selected threshold produced the following counts.

||Actually late|Actually on time|
|-|-:|-:|
|**Flagged**|485 (true positives)|12,013 (false positives)|
|**Not flagged**|187 (false negatives)|5,918 (true negatives)|

Of the 12,498 orders flagged, 96.1% were false positives. Because the threshold flagged two-thirds of all orders, the false-positive group is very large and partly reflects the calibration problem described in Section 7, not only errors in the ranking.

### 8.1 False positives vs true negatives

False positives are orders the model flagged as potentially late that were delivered on time. True negatives are on-time orders the model correctly left unflagged. Comparing the two shows which characteristics push the model to flag an order that turns out to be on time.

|Feature|False positives|True negatives|
|-|-:|-:|
|Promised days|20.66|23.95|
|Distance (km)|698.33|323.05|
|Total freight|28.15|18.49|
|Total price|153.66|103.76|
|Total weight (g)|2,328.21|1,499.65|
|Number of items|1.111|1.186|
|Number of sellers|1.001|1.053|
|Missing weight (%)|0.0333|0.0338|

False positives had shorter promised delivery times, longer delivery distances, higher freight costs, higher order values and greater product weights than true negatives. The difference was largest for distance, which averaged about 698 km among false positives and 323 km among true negatives.

The number of items and the number of sellers were slightly lower among false positives, and the share of orders with missing weight was almost identical in the two groups (a handful of orders in each).

These findings suggest that the model raises most of its false alerts on on-time orders that look demanding to deliver, particularly those with long distances and high freight costs. This is a business cost, because those orders would be upgraded to premium shipping unnecessarily.

### 8.2 False negatives vs true positives

False negatives are late orders the model failed to flag. True positives are late orders it caught. Comparing the two shows which characteristics make the model miss a late order.

|Feature|False negatives|True positives|
|-|-:|-:|
|Promised days|9.68|14.60|
|Distance (km)|88.56|646.45|
|Total freight|9.84|27.25|
|Total price|61.43|185.87|
|Total weight (g)|847.94|2,936.47|
|Number of items|1.0267|1.1319|
|Number of sellers|1.00|1.00|
|Missing weight (%)|0|0|

False negatives had much shorter promised delivery times, much shorter distances, lower freight costs, lower order values and lighter products than true positives. The average distance was about 89 km for false negatives and 646 km for true positives, and the average weight was about 848 g against 2,936 g.

The average number of sellers was 1.00 in both groups, indicating little difference between them and none had a missing weight, and the number of items was similar.

The model therefore catches late orders that involve long distances and high delivery costs far better than late orders that are short-distance and low-cost.

### 8.3 Performance by promised delivery time

The test set was divided into four promised-delivery groups. The first group (3 to 10 days, inclusive) contains 2,901 orders, which is 15.59% of the test set.

|Promised delivery time|Orders|Actually late|Late rate|Recall|Late orders missed|Share of all missed|
|-|-:|-:|-:|-:|-:|-:|
|3 to 10 days|2,901|336|11.58%|58.63%|139|74.3%|
|11 to 20 days|6,386|187|2.93%|83.96%|30|16.0%|
|21 to 30 days|5,788|124|2.14%|93.55%|8|4.3%|
|Above 30 days|3,528|25|0.71%|60.00%|10|5.3%|
|**Total**|**18,603**|**672**|**3.61%**|**72.17%**|**187**|**100%**|

In the test period the late rate fell steadily as the promise got longer: 11.58% for 3 to 10 days, 2.93% for 11 to 20, 2.14% for 21 to 30 and 0.71% above 30.

The model did not perform equally well across the groups. Recall was lowest among orders promised in 3 to 10 days (58.63%), against 83.96% and 93.55% in the next two groups. The above-30-day group also had a recall of 60%, but that rests on only 25 late orders (15 caught), so it should be interpreted with caution.

The 3-to-10-day group holds half of all late orders (336 of 672, 50.0%), so it naturally contributes many of the misses. However, it accounts for 74.3% of all 187 false negatives (139 missed orders), well above its 50% share of late orders. Its low recall is therefore a real weakness and not only a consequence of its size.

### 8.4 Overall interpretation and business implications

The model's errors are not spread evenly across order characteristics. It is better at identifying late deliveries involving long distances, high freight costs and heavy products, but it raises many false alerts on on-time orders with those same characteristics. It also misses a large share of late orders that are short-distance and low-cost.

The most important finding is the weak recall among orders promised in 3 to 10 days. This group had the highest late rate (11.58%) and half of all late orders, yet the model missed 41% of its late orders, and these misses make up about three-quarters of all missed late orders.

For the intended use, upgrading flagged orders to expedited shipping, a missed late order is a lost chance to prevent or reduce a delay, and a false positive is an unnecessary premium shipping cost. The model faces two operational challenges: it flags a large proportion of on-time orders, creating potentially unnecessary intervention costs, while still missing a substantial share of late orders: it flags two-thirds of all orders and still misses the short-promise orders where lateness is most common.

The pattern also suggests that distance, freight cost and product characteristics alone are not enough to identify all late deliveries. Other factors not captured in the available features may drive delays, especially for short-distance, short-promise orders. This is a hypothesis for further work, not a finding.

### 8.5 Limitations of this analysis

* **Descriptive only.** The comparisons do not show that any feature caused the errors.
* **Overlapping features.** Distance, freight, weight and price are correlated and partly measure the same thing.
* **Group means.** Price, freight, weight and distance are right-skewed, so group means are pulled up by a few large orders. Group medians would be a more robust comparison.
* **One test period.** The three test months had a low late rate (3.6%) and a shifted mix of promised delivery times, so the patterns may not generalize to other periods.
* **A threshold that did not transfer.** Because the selected threshold flagged 67% of test orders, the false-positive and false-negative groups reflect the calibration shift as well as the model's ranking.
* **Small late counts.** Some groups (for example, orders promised above 30 days) contain very few late orders.



## 9\. Limitations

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

## 10\. Recommendations and further work

1. **Do not deploy** this model or its fixed threshold.
2. **Set the alert level by a flag budget** (the top X% of orders by risk each period) instead of a fixed probability, since the ranking is more stable than the probabilities.
3. **Recalibrate on recent data** with a chronological validation scheme, and monitor the flag rate and the input distributions (especially promised days) over time.
4. **Look for stronger signals:** features from seller and carrier history built only from past orders, regional and calendar effects, and a closer study of the months with extreme late rates.
5. **Measure the real costs** of expedited shipping and of a late delivery, then set the recall floor from them.
6. **Add feature importance (for example, permutation importance on the validation folds) to confirm which features the model relies on.**

