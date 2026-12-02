# Decision Log: Olist Late-Delivery Project

Data: Olist Brazilian E-Commerce Public Dataset (Kaggle), CC BY-NC-SA 4.0. Credit: Olist.
Table: `olist\\\\\\\_dataset.csv`, 99,441 rows, one row per `order\\\\\\\_id`.

## 1\. Problem scope

* Prediction moment: at the time of purchase
* Target: order arrives late (actual arrival date later than the promised date)
* Unit of analysis: one order
* Label: 6,534 late of 96,470 labelable orders (about 6.8%)
* Success metric: Best precision subject to a minimum recall X.

&#x09; - Action: when the model flags an order as likely late, the business upgrades it to expedited shipping at its own expense.

&#x20; 	 - Cost of a false positive: the premium shipping fee paid for an order that would have arrived on time anyway.

&#x20; 	 - Cost of a false negative: a late order that was not rescued (assumed to risk customer churn and lost trust; not yet tested).

&#x20; 	 - X is set with the business. Flagging more orders raises recall but lowers precision, so X decides how much wasted shipping the business accepts.

&#x20;	 - Accuracy is not used, because only 6.8% of orders are late.

&#x09;

.Baseline: "always predict on time".

&#x09;  - Recall 0%, precision undefined (it flags nothing).

&#x20; 	  - Accuracy 93.2%, recorded for reference only.

&#x20; 	  - A real model must catch late orders at the target recall with precision above the base rate of 6.8%, which is what random flagging would give.



## 2\. Which orders get a label

An order can only be labeled late or on time if both dates exist: the actual arrival (`order\\\\\\\_delivered\\\\\\\_customer\\\\\\\_date`) and the promise (`order\\\\\\\_estimated\\\\\\\_delivery\\\\\\\_date`).

|Status|Count|Action|Reason type|Note|
|-|-|-|-|-|
|delivered, with arrival date|96,470|Keep|Labelable|Both dates exist, so late or on time can be computed.|
|delivered, no arrival date|8|Exclude|Outcome not observed (contradictory row)|Status says delivered but no arrival is recorded, so the row can't be trusted or labeled. About 0.008% of delivered orders, so the impact is negligible.|
|shipped|1,107|Exclude|Outcome not observed|Left the seller (carrier date exists) but no arrival recorded. Reviews can't prove arrival, since surveys also go out when the promised date passes.|
|invoiced|314|Exclude|Outcome not observed|Billed but no carrier or arrival date. Earlier in the order's life, so the outcome is unknown.|
|processing|301|Exclude|Outcome not observed|No carrier or arrival date. Still at the seller stage when the data was captured, and we don't know how it ends.|
|approved|2|Exclude|Outcome not observed|No carrier or arrival date. Too few rows to affect the model.|
|created|5|Exclude|Outcome not observed|Same pattern as approved.|
|canceled|625|Exclude|Out of scope|619 of 625 (about 99%) have no arrival date, and a canceled order never became a delivery. 6 have an arrival date; excluded anyway.|
|unavailable|609|Exclude|Out of scope|All 609 have no carrier or arrival date. All were approved, so the likely story is "approved, then failed later" (a hypothesis, not confirmed). 6 have item rows; cause unknown.|
|**Total**|**99,441**|||Reconciles: 96,470 kept + 2,971 excluded|

## 3\. Limitations

* **Excluding canceled and unavailable orders:** The model only learns from orders that reached delivery, so it never sees what failed orders look like. If failures are linked to certain sellers or product categories, the model's picture of the business is rosier than reality.
* **Excluding shipped, invoiced and processing orders:** These outcomes aren't observed yet, and we don't know how they end. If orders that stall are more likely to be late, the training data under-represents lateness.
* **Review-timing rescue for shipped orders:** A survey created before the promised date suggests the package arrived, but this can only recover on-time labels. Late shipped orders stay invisible, so rescuing would inflate the on-time share.
* **Delivery timestamps:** The documentation doesn't say how the arrival date was recorded (carrier scan, system update, or customer confirmation), so it may lag behind the real arrival.
* **Scope of the data:** Orders from 2016 to 2018 on one platform, so results describe that period and may not generalize.
* **Rates in small groups** (for example multi-seller orders) rest on very few late orders and are unreliable.
* **Associations, not causes:** The late-rate patterns above are associations. Features such as freight and price may stand in for distance, weight or product type.
* \- Distance is a straight line between zip-code areas, not the road route, and is approximate for short trips.
* **Exploration used all data:** the exploratory analysis included the test period; no feature was dropped because of it.
* **Threshold transfer:** the threshold came from pooled folds with different base rates and was applied to a model trained on more data.





## 4\. Split and modeling decisions

|Decision|Choice|Reason|
|-|-|-|
|Split|Time-based: train before 2018-06-01 (77,867 orders), test from 2018-06-01 (18,603 orders)|The model predicts future orders from past ones; a shuffle would use the future to predict the past.|
|Test set|Locked, used once|Keeps the final score honest.|
|Validation|5-fold `TimeSeriesSplit` on training data sorted by purchase date|Each fold validates on later data than it trained on.|
|Preprocessing|Median imputation and scaling inside the pipeline|Anything learned from data is learned from the training part of each fold only.|
|Validation metric|Average precision divided by the late rate of the same fold|A model with no skill scores 1 on this ratio, so folds with very different late rates are comparable.|
|Models compared|Logistic regression (mean ratio 1.716) and regularized HistGradientBoosting (1.740)|The gap (+0.024, standard error about 0.062) is within noise, so the models are tied.|
|Model carried forward|HistGradientBoosting (`max\\\\\\\\\\\\\\\_depth=3`, `learning\\\\\\\\\\\\\\\_rate=0.05`, `min\\\\\\\\\\\\\\\_samples\\\\\\\\\\\\\\\_leaf=20`, `early\\\\\\\\\\\\\\\_stopping=False`, `random\\\\\\\\\\\\\\\_state=42`)|Better in the later folds and able to capture non-linear patterns. This is a practical choice, not a proven win.|
|Operating point|Proposed 50% recall floor, threshold 0.05844|Marginal precision was 14.35% for the 30% to 50% slice (above the 8.3% no-skill level) and 8.05% for the 50% to 70% slice (below it). To be confirmed with the business.|





## 5\. Features

* \- promised\_days (estimated delivery date minus purchase date, in days): safe at purchase time. Weak on its own, with signal at the extremes (10.4% late under 10 days, 2.25% at 40+, against 6.8% overall). Kept as a candidate. Details: notebooks/01\_data\_exploration.ipynb.



|Feature|Source|Safe at purchase?|Late-rate finding|Status|
|-|-|-|-|-|
|promised\_days|derived (estimated delivery date minus purchase date)|Yes|10.4% late under 10 days, 2.25% at 40+ days, close to 6.8% in the middle|Weak candidate|
|n\_items|order\_items|Yes|6.9% for 1 item, about 5% for 2+ items|Weak candidate|
|n\_sellers|order\_items|Yes|About 1% for 2+ sellers, but only about 13 late orders|Weak candidate, may overlap with n\_items|
|total\_freight|order\_items|Yes|Rises steadily across five equal-sized bins, from about 4.4% (lowest fifth) to about 8.1% (highest fifth)|Candidate, strongest so far|
|total\_price|order\_items|Yes|Rises more weakly, from about 5.9% (lowest fifth) to about 7.5% (highest fifth)|Weak candidate|
|total\_weight\_g|products via order\_items|Yes|Late rate zigzags between 6.1% and 7.5% across five equal-sized weight bins (lift 0.90 to 1.11 against the 6.8% baseline). The heaviest fifth is highest at 7.5%, but the pattern is not steady.|Weak Candidate|
|dist|derived (sellers, customers, geolocation)|Yes|Late rate climbs steadily across five equal-sized bins from 4.6%(under 118km) to 9.7%(over 877km); lift 0.67 to 1.43|Strongest Candidate so far|



Correlations (Spearman): total\_price and total\_freight 0.47, total\_freight and n\_items 0.38, total\_price and n\_items 0.18. No pair is close to a copy, so all are kept for now. Total\_freight mixes weight, package size and distance; the data cannot separate them yet.



Rule for every feature: check the late rate across its range against the 6.8% baseline, and check the group sizes before trusting a rate.





Missing weights: 22 orders had a blank or zero (0 g) product weight, so their weight total was unreliable. Their total\_weight\_g was set to NaN and they carry weight\_missing = True.



Correlations (Spearman): total\_weight\_g and total\_price 0.54, total\_weight\_g and total\_freight 0.49, total\_price and total\_freight 0.47. All moderate, so all kept for now. Weight and freight are only moderately related, which suggests freight also reflects something else, possibly distance (untested).







Distance: straight-line (haversine) km between seller and customer zip-code areas, taking the farthest seller per order. 480 orders have no distance because a zip was missing from the geolocation table or had coordinates outside Brazil; left as NaN. Associated with lateness, not proven causal.



Correlations (Spearman): dist and total\_freight 0.59, dist and total\_price 0.11, dist and total\_weight\_g 0.03. Distance carries information that weight and price do not, and partly overlaps with freight.







**PROPOSED RECALL FLOOR: 50%,  to be confirmed with the business**

Increasing recall from 30% to 50% produces additional alerts with 14.35% marginal precision, above the 8.3% baseline, while increasing recall from 50% to 70% yields only 8.05% below the baseline. A 50% recall floor therefore offers a reasonable balance between detecting late deliveries and avoiding costly false alerts, subject to the business's tolerance for missed late deliveries and alert-inspection



## 6\. Test outcome

* Average precision 0.0545 against a no-skill level of 0.0361 (ratio 1.51): the ranking holds up modestly.
* At the validation threshold: recall 72.2%, precision 3.9% (test late rate 3.6%), 67.2% of orders flagged (31.0% in validation). The threshold did not transfer, so the 50% recall floor is **not validated**.
* Contributing factors found: probabilities that move with the period (mean predicted 5.6% in validation, 9.2% on test), a lower test late rate, and a shift in promised days (under-10-day promises rose from 0.5% to 12.4% of orders).
* Post-hoc diagnostic (not used to change the result): flagging the top 31% of test orders gave 4.2% precision and 35.9% recall.
* Conclusion: the model is not ready for deployment. See `reports/findings.md`.



## 7\. Open items

* Seller n\_sellers vs n\_items overlap test (parked)
* Recalibration on recent data and a flag-budget alert rule
* Features aimed at short-promise orders
* Move the remaining feature code (aggregations, distance) into `src/`; the label function `make\_is\_late` is already there

