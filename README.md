# Olist Late-Delivery Prediction

Predicting, at the moment of purchase, which Olist marketplace orders will arrive after their promised delivery date. The project covers the full workflow: problem framing, scoping, leakage-aware feature building, time-ordered validation, a locked test set and an honest evaluation of what held up and what did not.

Status: the analysis is complete as an experiment. The model is not ready for deployment (see below).

## Result in brief

* 96,470 delivered orders, split by time: 77,867 for training (Sep 2016 to May 2018) and 18,603 for testing (Jun to Aug 2018).
* A regularized gradient-boosting model ranks late orders about **1.5 times better than chance** on the locked test set (average precision 0.0545 against a no-skill level of 0.0361).
* The alert threshold chosen in validation **did not transfer**: it flagged 67% of test orders with 3.9% precision (the test late rate is 3.6%). The model is **not ready for deployment**.
* A likely cause is a shift in the inputs: orders promised in under 10 days went from 0.5% of training orders to 12.4% of test orders.
* A plausible contributor is a shift in the inputs: orders promised in 3 to 10 days rose from 1.3% of training orders to 15.6% of test orders.
* An error analysis on the test set showed that the model misses late orders most often when the promised delivery time is short: orders promised in 3 to 10 days hold half of all late orders but 74% of the missed ones (recall 58.6% there, against 72.2% overall).
* Permutation importance on the validation folds shows that the model relies mostly on distance, promised delivery days and freight.

Full write-up: [`Report/findings.md`](Report/findings.md). Every scoping and feature decision is recorded in [`decisions.md`](decisions.md).

## The problem

When the model flags an order as likely late, the business upgrades it to expedited shipping at its own expense. A wrong flag wastes the shipping premium, so the goal is the **best precision subject to a minimum recall**, and accuracy is not used (about 93% of orders are on time).

* **Target:** `is\\\\\\\_late`, equal to 1 when the arrival day is later than the promised day.
* **Unit of analysis:** one order.
* **Features (all known at purchase):** promised delivery window, number of items, number of sellers, total price, total freight, total product weight, farthest seller-to-customer distance, and a missing-weight flag.

## Repository structure

```
notebooks/
  01\\\\\\\_data\\\\\\\_exploration.ipynb   scope, label, feature building, exploratory analysis
  02\\\\\\\_modelling.ipynb          split, baseline, models, validation, threshold, test

src/

&#x20; features.py                 label logic (make\_is\_late)
Report/
  findings.md                 final report
experiment\\\\\\\_log.md           detailed experiment record
decisions.md                decision log (scope, features, limitations)
requirements.txt
data/                         not tracked (see below)
```

## How to run

1. Download the **Brazilian E-Commerce Public Dataset by Olist** from Kaggle and unzip the CSV files into `data/raw/`. The data is not included in this repository.
2. Create an environment and install the requirements: `pip install -r requirements.txt`.
3. Run `notebooks/01\\\\\\\_data\\\\\\\_exploration.ipynb` from top to bottom. It writes the modeling table to `data/processed/`.
4. Run `notebooks/02\\\\\\\_modelling.ipynb` from top to bottom.
5. Run pytest from the project root to check the label logic.

## Method highlights

* **Scoping with reconciled counts:** 2,971 of 99,441 orders were excluded with a documented reason (out of scope, or outcome not yet observed), and the counts add up.
* **Granularity handling:** item-level data was aggregated to one row per order before joining.
* **No leakage:** only purchase-time information is used, and imputation and scaling are learned inside the pipeline, from the training part of each fold only.
* **Time-based evaluation:** a chronological train/test split and expanding-window cross-validation, with average precision compared against each fold's own late rate.
* **Honest test:** the test set was used once, and diagnostics run afterwards are labeled as post-hoc.

## Key limitations

The test period had a much lower late rate than validation, and the input mix shifted. Orders without an observed outcome are excluded, and they concentrate in the latest months. The findings describe associations, not causes, and the cost of a missed late delivery was assumed and not measured. See section 8 of the findings report for the full list.

## Data and license

Data: Olist Brazilian E-Commerce Public Dataset, provided by Olist (Kaggle), licensed under CC BY-NC-SA 4.0 (non-commercial, share-alike). Credit to Olist. No rows of the dataset are included in this repository.

Author: Philip kasumbi

