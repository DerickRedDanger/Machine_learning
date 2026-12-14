# Feature Engineering and Model Behavior: A Titanic Case Study

This project serves both as a machine-learning study and as a demonstration of
a reproducible experimentation workflow.

Using the Titanic dataset as a controlled environment, the project investigates
how different feature-engineering strategies affect several classical machine-
learning models. Rather than focusing only on achieving the highest possible
score, the study aims to understand why particular feature representations help
some models, harm others, or become redundant when combined.

The process covers dataset exploration, feature engineering, controlled
experiments, model-specific feature selection, and finally the construction and
tuning of the strongest resulting models.

Experiment definitions are maintained in
`titanic_ml/common/experiments/config.py`, while experiment results and the
configurations used to produce them are stored under `titanic_ml/results/`.

## Current leaderboard

Leaderboard
| experiment                                       | model_name    |   test_accuracy_mean |   test_f1_mean |
|:-------------------------------------------------|:--------------|---------------------:|---------------:|
| fe05__title__xgb                                 | xgb           |                0.836 |          0.772 |
| cb05__fare_and_fare_per_ticket_full_context__xgb | xgb           |                0.834 |          0.772 |
| fe05__title__svc                                 | svc           |                0.834 |          0.771 |
| fe09__ticket_group_size_full_context__svc        | svc           |                0.833 |          0.772 |
| fe05__title__random_forest                       | random_forest |                0.832 |          0.768 |
| fe04__cabin_features__xgb                        | xgb           |                0.832 |          0.767 |
| cb02__age_imputed_title_and_bins__svc            | svc           |                0.831 |          0.767 |
| cb03__age_imputed_title_pclass_and_bins__svc     | svc           |                0.831 |          0.767 |
| fe09__ticket_group_size_fitted__svc              | svc           |                0.831 |          0.767 |
| fe06__age_imputation_title__svc                  | svc           |                0.829 |          0.764 |

## Dataset exploration (EDA)

### Dataset overview

- 891 passengers
- 12 features (including target)
- Missing values concentrated in Age and Cabin
- No duplicate rows
- Binary Target (61.6% dead, 38.4% survived)


<details>
<summary>Reference:</summary>

- **Dataframe Health**:

|                      |                                                                                                                      |
|:---------------------|:---------------------------------------------------------------------------------------------------------------------|
| rows                 | 891                                                                                                                  |
| columns              | 12                                                                                                                   |
| duplicate_rows       | 0                                                                                                                    |
| duplicate_%          | 0.0                                                                                                                  |
| rows_with_missing    | 708                                                                                                                  |
| rows_with_missing_%  | 79.46                                                                                                                |
| total_missing_values | 866                                                                                                                  |
| dataFrame_columns    | ['PassengerId', 'Survived', 'Pclass', 'Name', 'Sex', 'Age', 'SibSp', 'Parch', 'Ticket', 'Fare', 'Cabin', 'Embarked'] |
| memory_usage         | Total memory usage: 315.03 KB                                                        
|                      |                                                                                                                      |

- **Dataframe summary**:

|             | dtype   |   non_null_count |   missing_count |   missing_% |   unique |   cardinality_% | cardinality_label   | top_value           |   dominance_% | dominance_label   | bottom_value             |
|:------------|:--------|-----------------:|----------------:|------------:|---------:|----------------:|:--------------------|:--------------------|--------------:|:------------------|:-------------------------|
| PassengerId | int64   |              891 |               0 |        0    |      891 |          100    | potential_id        | 891                 |      0.112233 | balanced          | 12                       |
| Survived    | int64   |              891 |               0 |        0    |        2 |            0.22 | low_cardinality     | 0                   |     61.6162   | some_dominance    | 1                        |
| Pclass      | int64   |              891 |               0 |        0    |        3 |            0.34 | low_cardinality     | 3                   |     55.1066   | some_dominance    | 2                        |
| Name        | object  |              891 |               0 |        0    |      891 |          100    | potential_id        | Dooley, Mr. Patrick |      0.112233 | balanced          | Bonnell, Miss. Elizabeth |
| Sex         | object  |              891 |               0 |        0    |        2 |            0.22 | low_cardinality     | male                |     64.7587   | some_dominance    | female                   |
| Age         | float64 |              714 |             177 |       19.87 |       89 |            9.99 | high_cardinality    | MISSING             |     19.8653   | balanced          | 74.0                     |
| SibSp       | int64   |              891 |               0 |        0    |        7 |            0.79 | low_cardinality     | 0                   |     68.2379   | some_dominance    | 5                        |
| Parch       | int64   |              891 |               0 |        0    |        7 |            0.79 | low_cardinality     | 0                   |     76.0943   | some_dominance    | 6                        |
| Ticket      | object  |              891 |               0 |        0    |      681 |           76.43 | high_cardinality    | 347082              |      0.785634 | balanced          | STON/O2. 3101282         |
| Fare        | float64 |              891 |               0 |        0    |      248 |           27.83 | high_cardinality    | 8.05                |      4.82604  | balanced          | 10.5167                  |
| Cabin       | object  |              204 |             687 |       77.1  |      148 |           16.61 | high_cardinality    | MISSING             |     77.1044   | some_dominance    | C148                     |
| Embarked    | object  |              889 |               2 |        0.22 |        4 |            0.45 | low_cardinality     | S                   |     72.2783   | some_dominance    | MISSING                  |

- **Sample from the dataframe**:

|   PassengerId |   Survived |   Pclass | Name                                                | Sex    |   Age |   SibSp |   Parch | Ticket           |    Fare | Cabin   | Embarked   |
|--------------:|-----------:|---------:|:----------------------------------------------------|:-------|------:|--------:|--------:|:-----------------|--------:|:--------|:-----------|
|             1 |          0 |        3 | Braund, Mr. Owen Harris                             | male   |    22 |       1 |       0 | A/5 21171        |  7.25   | nan     | S          |
|             2 |          1 |        1 | Cumings, Mrs. John Bradley (Florence Briggs Thayer) | female |    38 |       1 |       0 | PC 17599         | 71.2833 | C85     | C          |
|             3 |          1 |        3 | Heikkinen, Miss. Laina                              | female |    26 |       0 |       0 | STON/O2. 3101282 |  7.925  | nan     | S          |
|            48 |          1 |        3 | O'Driscoll, Miss. Bridget                           | female |   nan |       0 |       0 | 14311            |  7.75   | nan     | Q          |
|           392 |          1 |        3 | Jansson, Mr. Carl Olof                              | male   |    21 |       0 |       0 | 350034           |  7.7958 | nan     | S          |
|           647 |          0 |        3 | Cor, Mr. Liudevit                                   | male   |    19 |       0 |       0 | 349231           |  7.8958 | nan     | S          |
|           707 |          1 |        2 | Kelly, Mrs. Florence "Fannie"                       | female |    45 |       0 |       0 | 223596           | 13.5    | nan     | S          |
|           889 |          0 |        3 | Johnston, Miss. Catherine Helen "Carrie"            | female |   nan |       1 |       2 | W./C. 6607       | 23.45   | nan     | S          |
|           890 |          1 |        1 | Behr, Mr. Karl Howell                               | male   |    26 |       0 |       0 | 111369           | 30      | C148    | C          |
|           891 |          0 |        3 | Dooley, Mr. Patrick                                 | male   |    32 |       0 |       0 | 370376           |  7.75   | nan     | Q          |

</details>

---

### Numerical features



**General observations.**

- **Outliers:**
    - Age: 11 (1.54%)
    - SibSp: 46 (5.16%)
    - Parch: 213 (23.91%)
    - Fare: 116 (13.2%)

- **Distributions:**
    - Pclass: Moderate skew and normal Tail
    - Age: Low skew and normal tail
    - SibSp: High skew and heavy tail
    - Parch: High skew and heavy tail
    - Fare: High skew and heavy tail

- **Correlation with the target variable:**

    |             |   Survived |
    |:------------|-----------:|
    | Pclass      |     -0.338 |
    | Fare        |      0.257 |
    | Parch       |      0.082 |
    | Age         |     -0.077 |
    | SibSp       |     -0.035 |
    | PassengerId |     -0.005 |

    - Pclass has the strongest linear relationship with survival. Were passengers in higher classes better positioned to reach the lifeboats, or did they receive preferential treatment?

    - Fare shows the second strongest linear relationship with survival after Pclass.

    - Age has a surprisingly weak linear correlation. Would a nonlinear transformation capture its information better? Or perhaps grouping?

- **Preprocessing considerations**:

    - Fare contains many extreme values, likely to benefit from scaling or transformation.
    - Age has 20% missing values, too many for a median imputation to suffice. will likely require a more informative imputation to make the most of it.
    - PassengerId is purely an identifier, thus unlikely to contribute to predictions.

- **Feature engineering ideas**:


    - Some third-class passengers paid more than first-class passengers. This suggests Fare may represent the total price paid by a travelling group rather than an individual passenger.



<details>
<summary>Reference:</summary>

---

**Numerical summary:**

 - **PassengerId:**

|                      |                                                                                                                      |
|:------------------------|:--------------------|
| count                   | 891.0               |
| mean                    | 446.0               |
| std                     | 257.3538420152301   |
| min                     | 1.0                 |
| 25%                     | 223.5               |
| 50%                     | 446.0               |
| 75%                     | 668.5               |
| max                     | 891.0               |
| missing_count           | 0                   |
| missing_%               | 0.0                 |
| outlier_count           | 0                   |
| outlier_%               | 0.0                 |
| skew                    | 0.0                 |
| skew_classification     | low skew            |
| kurtosis                | -1.1999999999999997 |
| kurtosis_classification | normal_tails        |

- **Pclass:**

|                      |                                                                                                                      |
|:------------------------|:--------------------|
| count                   | 891.0               |
| mean                    | 2.308641975308642   |
| std                     | 0.836071240977049   |
| min                     | 1.0                 |
| 25%                     | 2.0                 |
| 50%                     | 3.0                 |
| 75%                     | 3.0                 |
| max                     | 3.0                 |
| missing_count           | 0                   |
| missing_%               | 0.0                 |
| outlier_count           | 0                   |
| outlier_%               | 0.0                 |
| skew                    | -0.6305479068752845 |
| skew_classification     | moderate skew       |
| kurtosis                | -1.2800149715782825 |
| kurtosis_classification | normal_tails        |

- **Age:**

|                      |                                                                                                                      |
|:------------------------|:--------------------|
| count                   | 714.0               |
| mean                    | 29.69911764705882   |
| std                     | 14.526497332334042  |
| min                     | 0.42                |
| 25%                     | 20.125              |
| 50%                     | 28.0                |
| 75%                     | 38.0                |
| max                     | 80.0                |
| missing_count           | 177                 |
| missing_%               | 19.87               |
| outlier_count           | 11                  |
| outlier_%               | 1.54                |
| skew                    | 0.38910778230082693 |
| skew_classification     | low skew            |
| kurtosis                | 0.1782741536421022  |
| kurtosis_classification | normal_tails        |

- **SibSp:**

|                      |                                                                                                                      |
|:------------------------|:-------------------|
| count                   | 891.0              |
| mean                    | 0.5230078563411896 |
| std                     | 1.1027434322934317 |
| min                     | 0.0                |
| 25%                     | 0.0                |
| 50%                     | 0.0                |
| 75%                     | 1.0                |
| max                     | 8.0                |
| missing_count           | 0                  |
| missing_%               | 0.0                |
| outlier_count           | 46                 |
| outlier_%               | 5.16               |
| skew                    | 3.6953517271630565 |
| skew_classification     | high skew          |
| kurtosis                | 17.880419726645968 |
| kurtosis_classification | heavy_tails        |

- **Parch:**

|                      |                                                                                                                      |
|:------------------------|:--------------------|
| count                   | 891.0               |
| mean                    | 0.38159371492704824 |
| std                     | 0.8060572211299483  |
| min                     | 0.0                 |
| 25%                     | 0.0                 |
| 50%                     | 0.0                 |
| 75%                     | 0.0                 |
| max                     | 6.0                 |
| missing_count           | 0                   |
| missing_%               | 0.0                 |
| outlier_count           | 213                 |
| outlier_%               | 23.91               |
| skew                    | 2.7491170471010933  |
| skew_classification     | high skew           |
| kurtosis                | 9.778125179021648   |
| kurtosis_classification | heavy_tails         |

- **Fare:**

|                      |                                                                                                                      |
|:------------------------|:-------------------|
| count                   | 891.0              |
| mean                    | 32.204207968574636 |
| std                     | 49.6934285971809   |
| min                     | 0.0                |
| 25%                     | 7.9104             |
| 50%                     | 14.4542            |
| 75%                     | 31.0               |
| max                     | 512.3292           |
| missing_count           | 0                  |
| missing_%               | 0.0                |
| outlier_count           | 116                |
| outlier_%               | 13.02              |
| skew                    | 4.787316519674893  |
| skew_classification     | high skew          |
| kurtosis                | 33.39814088089868  |
| kurtosis_classification | heavy_tails        |


- **Correlation matrix:**

|             |   PassengerId |   Survived |   Pclass |    Age |   SibSp |   Parch |   Fare |
|:------------|--------------:|-----------:|---------:|-------:|--------:|--------:|-------:|
| PassengerId |         1     |     -0.005 |   -0.035 |  0.037 |  -0.058 |  -0.002 |  0.013 |
| Survived    |        -0.005 |      1     |   -0.338 | -0.077 |  -0.035 |   0.082 |  0.257 |
| Pclass      |        -0.035 |     -0.338 |    1     | -0.369 |   0.083 |   0.018 | -0.549 |
| Age         |         0.037 |     -0.077 |   -0.369 |  1     |  -0.308 |  -0.189 |  0.096 |
| SibSp       |        -0.058 |     -0.035 |    0.083 | -0.308 |   1     |   0.415 |  0.16  |
| Parch       |        -0.002 |      0.082 |    0.018 | -0.189 |   0.415 |   1     |  0.216 |
| Fare        |         0.013 |      0.257 |   -0.549 |  0.096 |   0.16  |   0.216 |  1     |



</details>

---

### Categorical features

**General observations.**

- **Cardinality**
    - Name: 100% - Potential Id
    - Sex: 0.22% - Low cardinality
    - Ticket: 76.43% - Higt cardinality
    - Cabin: 16.61% - High cardinality
    - Embarked: 0.45% - Low cardinality

- **Rare categories**
    - Name: No rare categories - too many unique values
    - Sex: No rare categories
    - Ticket: No rare categories - too many unique values
    - Cabin: No rare categories - too many unique values
    - Embarked: MISSING - 2 (0.22%)

- **Missing values**
    - Name: 0
    - Sex: 0
    - Ticket: 0
    - Cabin: 687 (77.1%)
    - Embarked: 2 (0.22%)

- **Feature engineering ideas**:
    - Name contains titles and family names.
    - Cabin is missing most of its values, could this be a signal in itself?
    - All cabins starts with a letter, position on the ship? deck?
    - Many passengers have the same ticket. Shared tickets? are they traveling in groups?


<details>
<summary>Reference:</summary>

**Categorical summary**:

- **Sex:**

| Sex    |   count |   percent |   Survived_0_% |   Survived_1_% |
|:-------|--------:|----------:|---------------:|---------------:|
| male   |     577 |     64.76 |          81.11 |          18.89 |
| female |     314 |     35.24 |          25.8  |          74.2  |

- **Embarked:**

| Embarked   |   count |   percent |   Survived_0_% |   Survived_1_% |
|:-----------|--------:|----------:|---------------:|---------------:|
| S          |     644 |     72.28 |          66.3  |          33.7  |
| C          |     168 |     18.86 |          44.64 |          55.36 |
| Q          |      77 |      8.64 |          61.04 |          38.96 |
| MISSING    |       2 |      0.22 |           0    |         100    |


**Categorical samples**:

- **Name:**

|                          |   count |   percent |   Survived_0_% |   Survived_1_% |
|:-------------------------|--------:|----------:|---------------:|---------------:|
| Dooley, Mr. Patrick      |       1 |      0.11 |            100 |              0 |
| Braund, Mr. Owen Harris  |       1 |      0.11 |            100 |              0 |
| Masselmani, Mrs. Fatima  |       1 |      0.11 |              0 |            100 |
| Moran, Mr. James         |       1 |      0.11 |            100 |              0 |
| Bonnell, Miss. Elizabeth |       1 |      0.11 |              0 |            100 |

- **Ticket:**

|                  |   count |   percent |   Survived_0_% |   Survived_1_% |
|:-----------------|--------:|----------:|---------------:|---------------:|
| 347082           |       7 |      0.79 |         100    |           0    |
| 1601             |       7 |      0.79 |          28.57 |          71.43 |
| 345765           |       1 |      0.11 |         100    |           0    |
| 382652           |       5 |      0.56 |         100    |           0    |
| STON/O2. 3101282 |       1 |      0.11 |           0    |         100    |

- **Cabin:**

|         |   count |   percent |   Survived_0_% |   Survived_1_% |
|:--------|--------:|----------:|---------------:|---------------:|
| MISSING |     687 |     77.1  |          70.01 |          29.99 |
| B69     |       1 |      0.11 |           0    |         100    |
| E101    |       3 |      0.34 |           0    |         100    |
| G6      |       4 |      0.45 |          50    |          50    |
| C148    |       1 |      0.11 |           0    |         100    |

</details>

---

### Initial preprocessing plan

- **drop:**
    - PassengerId
- **Impute:**
    - Age
    - Embarked
- **Engineer:**
    - Title
    - Deck
    - Family
    - Ticket_group
    - Age_bin
- **Investigate:**
    - Name 

---

### Initial hypotheses

#### Parch and SibSp
- Combine SibSp and Parch into family

#### Cabin
- Investigate if missingness is a signal
- Extract Deck

#### Name
- Investigate title
- ~~Investigate family name~~ - Discarded. SibSp and Parch already provide sufficient information

#### Age
- Investigate better imputation

#### Ticket
- Investigate ticket groups

#### Fare
- investigate effects of scaling and transformations
- Fare seems to be the price paid per ticket. Divide by family and ticket groups to find individual fare

## Baseline experiment

Before investigating feature engineering, a common baseline was established for
all evaluated models. This provides a fixed reference against which later
experiments can be compared.

### Baseline features

- Pclass
- Sex
- Age
- SibSp
- Parch
- Fare
- Embarked

`PassengerId`, `Name`, `Ticket`, and `Cabin` were not used directly in the
baseline. Although several of them later provided useful engineered features,
their raw representations were either identifier-like, highly sparse, or
high-cardinality.

### Models evaluated

- Logistic Regression
- K-Nearest Neighbors
- Support Vector Classifier
- Decision Tree
- Random Forest
- Extra Trees
- XGBoost

The baseline model configurations are defined in
`titanic_ml/common/experiments/config.py`. The exact configurations used for
executed experiments are also preserved in
`titanic_ml/results/experiments_used_config.json`.

Except for the final model-selection and tuning stages, all experiments use the
same baseline model parameters. Experimental changes are restricted to feature
engineering and preprocessing so that differences in performance can be
attributed as directly as possible to changes in the data representation.

### Result

| model_name    | accuracy      | f1            |
|:--------------|:--------------|:--------------|
| logreg        | 0.786 ± 0.018 | 0.713 ± 0.026 |
| knn           | 0.809 ± 0.021 | 0.742 ± 0.026 |
| svc           | 0.827 ± 0.015 | 0.76 ± 0.026  |
| decision_tree | 0.803 ± 0.023 | 0.702 ± 0.055 |
| random_forest | 0.822 ± 0.02  | 0.744 ± 0.041 |
| extra_trees   | 0.804 ± 0.012 | 0.721 ± 0.025 |
| xgb           | 0.826 ± 0.025 | 0.758 ± 0.041 |

### Observations

SVC and XGBoost produced the strongest initial baselines, followed closely by Random Forest.

Logistic Regression began with the weakest accuracy among the evaluated models, but its simplicity makes it a useful reference model. Its later response to explicit feature engineering also makes it particularly informative when studying how feature representation affects simpler linear models.

---

## Feature Investigation

Following the initial hypotheses, each original feature was investigated individually. Each new feature created from there were grouped inside their progenitor feature, together with each of their experiments.

### Parch and SibSp

#### Hypothesis

SibSp and Parch describe complementary aspects of family composition.

Combining them into FamilySize may strengthen the information available to the model.

A binary IsAlone feature may further highlight passengers travelling alone.


#### Experiments performed:

#### Fe01__family

Experiment testing the effects of the creation of the features Familysize and IsAlone, and whether they effectively replace SibSp and Parch.

<details>
<summary>Conclusion</summary>

##### Interpretation

- Verdict: model_specific_mixed
- Recommended for specific models:
  - logreg: test_accuracy_mean: 0.009
  - decision_tree: test_accuracy_mean: 0.003
    - Secondary gains:
      - test_f1_mean: 0.01

##### Conclusion

Small impact overall. LogReg improved slightly.
Apparently, most models already manage to extract the information from SibSp and Parch, making this feature engineering mostly unescessary.

One exception being LogReg, which had a small gain in accuracy. Was it unable to make the most of these features on its own? or it just gained from receiving processed information?

</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline

| reference_group   | compare_group   | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:----------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | fe01__family    | logreg        |                          0.786 |                        0.795 |                      0.009 |                    0.713 |                  0.721 |                0.008 |
| baseline__raw     | fe01__family    | knn           |                          0.809 |                        0.805 |                     -0.004 |                    0.742 |                  0.737 |               -0.005 |
| baseline__raw     | fe01__family    | svc           |                          0.827 |                        0.826 |                     -0.001 |                    0.76  |                  0.756 |               -0.004 |
| baseline__raw     | fe01__family    | decision_tree |                          0.803 |                        0.806 |                      0.003 |                    0.702 |                  0.712 |                0.01  |
| baseline__raw     | fe01__family    | random_forest |                          0.822 |                        0.816 |                     -0.006 |                    0.744 |                  0.735 |               -0.009 |
| baseline__raw     | fe01__family    | extra_trees   |                          0.804 |                        0.806 |                      0.002 |                    0.721 |                  0.726 |                0.005 |
| baseline__raw     | fe01__family    | xgb           |                          0.826 |                        0.826 |                      0     |                    0.758 |                  0.756 |               -0.002 |

##### Summary

| compare_group   |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:----------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| fe01__family    |                     0.000428571 |                         -0.006 |                          0.009 |               0.000428571 |                   -0.009 |                     0.01 |

</details>

#### cb07__family_features

This experiment keeps both the engineered and original family to see if they complimet each other.

<details>
<summary>Conclusion</summary>


#### Interpretation

- Verdict: mixed
- Recommended for specific models:
  - logreg: test_accuracy_mean: 0.004
  - decision_tree: test_accuracy_mean: 0.004
    - Secondary gains:
      - test_f1_mean: 0.012
  - extra_trees: test_accuracy_mean: 0.003
  - xgb: test_accuracy_mean: 0.003


#### Conclusion

The results suggest that FamilySize and IsAlone contain useful information, but
not enough to replace SibSp and Parch. Instead, the engineered features appear
to complement the original representation for some models.

Logistic Regression remained one of the main beneficiaries, while Decision Tree
and XGBoost also showed small improvements. Random Forest recovered the losses
observed in fe01, suggesting that replacing the original features discarded
information, whereas keeping both representations preserved it.

Overall, the combination produced small but broadly positive results, indicating
that FamilySize and IsAlone are better viewed as complementary features than as
replacements for SibSp and Parch.

</details>

<details>
<summary>Experiment details</summary>

#### Comparison vs baseline__raw

| reference_group   | compare_group         | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:----------------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | cb07__family_features | logreg        |                          0.786 |                        0.79  |                      0.004 |                    0.713 |                  0.719 |                0.006 |
| baseline__raw     | cb07__family_features | knn           |                          0.809 |                        0.801 |                     -0.008 |                    0.742 |                  0.733 |               -0.009 |
| baseline__raw     | cb07__family_features | svc           |                          0.827 |                        0.828 |                      0.001 |                    0.76  |                  0.763 |                0.003 |
| baseline__raw     | cb07__family_features | decision_tree |                          0.803 |                        0.807 |                      0.004 |                    0.702 |                  0.714 |                0.012 |
| baseline__raw     | cb07__family_features | random_forest |                          0.822 |                        0.824 |                      0.002 |                    0.744 |                  0.752 |                0.008 |
| baseline__raw     | cb07__family_features | extra_trees   |                          0.804 |                        0.807 |                      0.003 |                    0.721 |                  0.727 |                0.006 |
| baseline__raw     | cb07__family_features | xgb           |                          0.826 |                        0.829 |                      0.003 |                    0.758 |                  0.763 |                0.005 |

#### Summary

| compare_group         |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:----------------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| cb07__family_features |                      0.00128571 |                         -0.008 |                          0.004 |                0.00442857 |                   -0.009 |                    0.012 |

</details>

#### Overall conclusion

Overall, the experiments indicate that the relationship between SibSp and Parchis already well exploited by most models.

Constructing FamilySize and IsAlone alone rarely improves performance enough to justify replacing the original variables. However, keeping both the engineered and original representations often produces small positive gains, suggesting that the engineered features provide complementary information rather than strictly redundant information.

The strongest and most consistent improvements were observed for Logistic
Regression, indicating that simpler models benefit more from receiving explicit family-related representations than tree-based models.

#### Findings

- FamilySize and IsAlone do not consistently outperform the original SibSp and Parch features when used as replacements.

- Keeping both the engineered and original family features generally performs better than replacing the originals.

- Logistic Regression consistently benefits from engineered family features.

- Most tree-based models gain only modest improvements, suggesting they already extract much of the relationship between SibSp and Parch directly.

- FamilySize and IsAlone appear to provide complementary rather than redundant information.

#### Current recommendation

- Logistic Regression
    - SibSp + Parch + FamilySize + IsAlone.
    - The engineered features consistently improve performance, and the combination performs better than replacing the original variables.

- Decision Tree
    - SibSp + Parch + FamilySize + IsAlone may be worthwhile.
    - The gains are modest but consistently positive.

- Random Forest
    - Prefer the combined representation.

- Extra Trees
    - The combined representation provides small improvements but is not essential.

- XGBoost
    - Small improvement from the combined representation.
    - Either approach is acceptable.

- KNN
    - Prefer the original SibSp and Parch features.

- SVC
    - Prefer the original SibSp and Parch features.

---

### Cabin

#### Hypothesis

Cabin contains a very large proportion of missing values, while most other features are relatively complete. This suggests that the missingness may not be entirely random, but instead related to some characteristic of the passengers or the data collection process.

One possibility is that passengers whose cabin is unknown are systematically different from those whose cabin is known. For example, because around 70% of passengers without cabin information did not survive, the absence of cabin information may itself contain predictive information.

This hypothesis is tested through the Has_Cabin feature.

Cabin's values always starts with a letter, which likely points to a location within the ship, like its deck. Perhaps knowing the passenges' cabin position on the ship makes it easier to predict their survival.

This hypothesis is tested through the Deck feature.

#### Experiments performed:

#### fe02__has_cabin

Experiment meant to tests if the missingness of the cabins is a signal in itself.

<details>
<summary>Conclusion</summary>

##### Interpretation

- Verdict: model_specific_mixed
- Recommended for specific models:
  - logreg: test_accuracy_mean: 0.005
    - Secondary gains:
      - test_f1_mean: 0.01
  - extra_trees: test_accuracy_mean: 0.003

##### Conclusion

Negligible changes on its own, likely on the level of noise. Surprisingly, LogReg had a small improvement. Going to explore the impact of Deck and Deck + has_cabin to find out whether they complement each other or if Deck's enough on its own.

</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group   | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:----------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | fe02__has_cabin | logreg        |                          0.786 |                        0.791 |                      0.005 |                    0.713 |                  0.723 |                0.01  |
| baseline__raw     | fe02__has_cabin | knn           |                          0.809 |                        0.809 |                      0     |                    0.742 |                  0.743 |                0.001 |
| baseline__raw     | fe02__has_cabin | svc           |                          0.827 |                        0.825 |                     -0.002 |                    0.76  |                  0.756 |               -0.004 |
| baseline__raw     | fe02__has_cabin | decision_tree |                          0.803 |                        0.8   |                     -0.003 |                    0.702 |                  0.701 |               -0.001 |
| baseline__raw     | fe02__has_cabin | random_forest |                          0.822 |                        0.818 |                     -0.004 |                    0.744 |                  0.739 |               -0.005 |
| baseline__raw     | fe02__has_cabin | extra_trees   |                          0.804 |                        0.807 |                      0.003 |                    0.721 |                  0.729 |                0.008 |
| baseline__raw     | fe02__has_cabin | xgb           |                          0.826 |                        0.822 |                     -0.004 |                    0.758 |                  0.752 |               -0.006 |

##### Summary

| compare_group   |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:----------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| fe02__has_cabin |                    -0.000714286 |                         -0.004 |                          0.005 |               0.000428571 |                   -0.006 |                     0.01 |

</details>

#### fe03__deck

Testing the impact of the feature deck in the models. Expecting a higher impact than has_cabin, but not by a large margen, given that only 23% of the decks are know.

<details>
<summary>Conclusion</summary>

##### Interpretation

- Verdict: model_specific_mixed
- Recommended for specific models:
  - logreg: test_accuracy_mean: 0.005
  - knn: test_accuracy_mean: 0.009
    - Secondary gains:
      - test_f1_mean: 0.01

##### Conclusion

Cabin-derived features showed only minor impact. Interestingly, Logistic Regression gained exactly the same accuracy improvement (+0.005) as with Has_Cabin. At this point it is unclear whether this reflects a genuine pattern or simply coincidence, so later experiments will help determine which explanation is more likely.

However, approximately 77% of cabin values are missing, leaving usable cabin information for only about 23% of passengers. This severely limits the feature's potential contribution. The weak results may therefore reflect limited coverage rather than lack of predictive signal. Cabin-based features remain an interesting indicator, but their usefulness is constrained by the large amount of missing data.

</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group   | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:----------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | fe03__deck      | logreg        |                          0.786 |                        0.791 |                      0.005 |                    0.713 |                  0.722 |                0.009 |
| baseline__raw     | fe03__deck      | knn           |                          0.809 |                        0.818 |                      0.009 |                    0.742 |                  0.752 |                0.01  |
| baseline__raw     | fe03__deck      | svc           |                          0.827 |                        0.825 |                     -0.002 |                    0.76  |                  0.757 |               -0.003 |
| baseline__raw     | fe03__deck      | decision_tree |                          0.803 |                        0.8   |                     -0.003 |                    0.702 |                  0.701 |               -0.001 |
| baseline__raw     | fe03__deck      | random_forest |                          0.822 |                        0.813 |                     -0.009 |                    0.744 |                  0.734 |               -0.01  |
| baseline__raw     | fe03__deck      | extra_trees   |                          0.804 |                        0.799 |                     -0.005 |                    0.721 |                  0.719 |               -0.002 |
| baseline__raw     | fe03__deck      | xgb           |                          0.826 |                        0.822 |                     -0.004 |                    0.758 |                  0.751 |               -0.007 |

##### Summary

| compare_group   |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:----------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| fe03__deck      |                     -0.00128571 |                         -0.009 |                          0.009 |              -0.000571429 |                    -0.01 |                     0.01 |

</details>

#### fe04__cabin_features

Testing the impact of using both has_cabin and deck together, to see if this union generates better information or if they are redundant.

<details>
<summary>Conclusion</summary>

##### Interpretation

- Verdict: model_specific_mixed
- Recommended for specific models:
  - logreg: test_accuracy_mean: 0.005
    - Secondary gains:
      - test_f1_mean: 0.011
  - knn: test_accuracy_mean: 0.008
    - Secondary gains:
      - test_f1_mean: 0.01
  - xgb: test_accuracy_mean: 0.006

##### Conclusion

Results were surprising. Meanwhile the mean delta is essentially 0, this combination had greater influence on the models than deck or has_cabin. This suggests that the two features capture different aspects of the underlying information rather than simply encoding the same signal. 

Random forest was the model that suffered the most from it, One possible explanation is that Random Forest already extracts most of the available information from the existing variables, making the additional Cabin-derived features partially redundant.

Logreg continued to gain exactly 0.005 on all three attempts, meaning that its likely getting the same information from all three approaches, initially telling me that just using one of them would do. But Fe04 also increased its f1 by 0.011, meaning its actually generalizing better when using both features together

Knn gains were about the same as using Deck features, accuracy's slightly lower (-0.001), but the difference's small enough to be confused with noise or coincidence.

Xgb benefited from explicitly separating cabin presence (Has_Cabin) from cabin location (Deck), rather than having to infer both from a single feature. Enough to raise it to the top of the current leaderboard, with a mean accuracy of 0.832 (+0.006 compared to raw), ahead of Raw SVC by 0.005.

These results strengthen the hypothesis that Cabin contains useful information, although its practical value is heavily limited by the large amount of missing data.

</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group        | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:---------------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | fe04__cabin_features | logreg        |                          0.786 |                        0.791 |                      0.005 |                    0.713 |                  0.724 |                0.011 |
| baseline__raw     | fe04__cabin_features | knn           |                          0.809 |                        0.817 |                      0.008 |                    0.742 |                  0.752 |                0.01  |
| baseline__raw     | fe04__cabin_features | svc           |                          0.827 |                        0.825 |                     -0.002 |                    0.76  |                  0.757 |               -0.003 |
| baseline__raw     | fe04__cabin_features | decision_tree |                          0.803 |                        0.8   |                     -0.003 |                    0.702 |                  0.701 |               -0.001 |
| baseline__raw     | fe04__cabin_features | random_forest |                          0.822 |                        0.808 |                     -0.014 |                    0.744 |                  0.726 |               -0.018 |
| baseline__raw     | fe04__cabin_features | extra_trees   |                          0.804 |                        0.805 |                      0.001 |                    0.721 |                  0.728 |                0.007 |
| baseline__raw     | fe04__cabin_features | xgb           |                          0.826 |                        0.832 |                      0.006 |                    0.758 |                  0.767 |                0.009 |

##### Summary

| compare_group        |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:---------------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| fe04__cabin_features |                     0.000142857 |                         -0.014 |                          0.008 |                0.00214286 |                   -0.018 |                    0.011 |

</details>

#### Overall conclusion

Although none of the Cabin-derived features produced large improvements in isolation, combining Has_Cabin and Deck consistently outperformed either feature individually for several models.

This suggests that Cabin contains meaningful information, but its predictive power is fundamentally limited by the fact that approximately 77% of cabin values are missing.

#### Findings

- Cabin contains useful predictive information despite its extremely high missing rate.

- Separating Cabin into Has_Cabin and Deck preserves more information than using either feature alone.

- The usefulness of Cabin-derived features appears to be model dependent.


#### Working hypotheses

- Logistic Regression appears to benefit from explicit feature refinement. If this pattern continues across unrelated feature engineering experiments, it may indicate that the model performs better when informative relationships are made explicit rather than left for the model to infer.

- KNN may benefit from explicit one-hot representations of categorical information. Future experiments using additional categorical features will help determine whether this is a consistent pattern or simply an artifact of the Cabin experiments.

- XGBoost showed its largest improvement when Has_Cabin and Deck were used together rather than separately. This may indicate that the model benefits from having multiple related features available instead of relying on a single representation. Future experiments combining and fusing features will help determine whether this is a broader characteristic of the model.

#### Current recommendation

- Logistic Regression
    - Cabin Features

- KNN
    - Deck
    - Cabin Features

- XGBoost
    - Cabin Features

---

### Name

#### Hypothesis

Every passenger's name contains a title (e.g., Mr., Mrs., Miss., Master). These titles may encode information about the passenger's gender, approximate age, and social status.

Since Sex, Pclass and Fare already capture part of this information, I expect Title to provide only a modest improvement. Nevertheless, because it combines multiple characteristics into a single feature, it was worth investigating. Additionally, Title may prove useful for imputing missing Age values.

#### Experiments performed:


#### fe05__title

Title is expected to encode information related to the passenger's gender, age and social status. This experiment evaluates how much additional predictive power this feature provides beyond the variables already present in the baseline model.

<details>
<summary>Conclusion</summary>

##### Interpretation

- Verdict: strong_general
- Recommended for all models
- Mean delta: 0.016

##### Conclusion

Unlike the previous feature engineering experiments, Title produced consistent improvements across every tested model. The feature appears to summarize multiple passenger characteristics—including age, gender and social status—into a single, highly informative variable. Given the magnitude and consistency of the improvements, Title is a strong candidate for inclusion in future feature sets.

The addition of Title also reshaped the leaderboard. Title + XGBoost and Title + SVC moved into first and second place respectively, while Title + Random Forest climbed close behind Cabin Features + XGBoost.

One particularly interesting observation is that Logistic Regression improved by 0.039 accuracy, the largest gain obtained by any model from a single feature engineering experiment so far. Combined with its positive response to previous engineered features, this suggests that Logistic Regression benefits substantially from features that make informative relationships explicit, rather than requiring the model to infer them from the original variables.

</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group   | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:----------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | fe05__title     | logreg        |                          0.786 |                        0.825 |                      0.039 |                    0.713 |                  0.765 |                0.052 |
| baseline__raw     | fe05__title     | knn           |                          0.809 |                        0.822 |                      0.013 |                    0.742 |                  0.76  |                0.018 |
| baseline__raw     | fe05__title     | svc           |                          0.827 |                        0.834 |                      0.007 |                    0.76  |                  0.771 |                0.011 |
| baseline__raw     | fe05__title     | decision_tree |                          0.803 |                        0.823 |                      0.02  |                    0.702 |                  0.756 |                0.054 |
| baseline__raw     | fe05__title     | random_forest |                          0.822 |                        0.832 |                      0.01  |                    0.744 |                  0.768 |                0.024 |
| baseline__raw     | fe05__title     | extra_trees   |                          0.804 |                        0.82  |                      0.016 |                    0.721 |                  0.754 |                0.033 |
| baseline__raw     | fe05__title     | xgb           |                          0.826 |                        0.836 |                      0.01  |                    0.758 |                  0.772 |                0.014 |

##### Summary

| compare_group   |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:----------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| fe05__title     |                       0.0164286 |                          0.007 |                          0.039 |                 0.0294286 |                    0.011 |                    0.054 |

</details>

#### Overall conclusion

Title proved to be the most informative engineered feature explored so far, improving every tested model. Unlike previous feature engineering attempts, its benefits were both consistent and substantial.

One possible explanation is that Title summarizes several relevant passenger characteristics—such as gender, approximate age and social status—into a single feature. Rather than introducing entirely new information, it appears to organize information already present in the dataset into a representation that models can exploit more effectively.

#### Findings

- Title proved considerably more predictive than initially expected.

- Title is the first engineered feature to consistently improve every tested model.

- Logistic Regression obtained the largest improvement observed so far (+0.039 accuracy), reinforcing the hypothesis that explicit feature engineering benefits linear models.

#### Working hypotheses

- Title may be effective because it combines multiple weak signals (age, gender and social status) into a single informative feature.

- Logistic Regression appears to benefit substantially from explicit feature refinement. Future feature engineering experiments will help determine whether this remains a consistent pattern.

#### Current recommendation

- All models
    - Title feature

---

### Age

#### Hypothesis

Age is expected to influence survival because it affects both physical capability and independence during an emergency. Children may depend on accompanying adults, while elderly passengers may have reduced mobility. Adults occupy an intermediate range where physical capability and experience may both contribute to survival.

This investigation explores three independent questions:

- Can missing Age values be estimated more accurately than simple median imputation?
- Is Age better represented as a continuous or ordinal variable?
- Does combining both representations provide complementary information?

#### Experiments performed:

#### Age Imputation:

#### fe06__age_imputation_title

Age contains a substantial proportion of missing values. While median imputation provides a simple baseline, passenger title may provide additional information about likely age. This experiment tests median Age imputation grouped by Title. Group statistics are learned independently within each cross-validation training fold and applied to its validation fold, ensuring that validation observations do not influence the imputation statistics.

<details>
<summary>Conclusion</summary>


##### Interpretation

- Verdict: mixed
- Recommended for specific models:
  - decision_tree: test_accuracy_mean: 0.003
  - xgb: test_accuracy_mean: 0.003


##### Conclusion

Title-based Age imputation is a viable alternative to global median imputation, but the CV-safe results do not show a strong general advantage. Its effects are model-dependent and generally small, with KNN showing a meaningful deterioration.

</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group              | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:---------------------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | fe06__age_imputation_title | logreg        |                          0.786 |                        0.788 |                      0.002 |                    0.713 |                  0.714 |                0.001 |
| baseline__raw     | fe06__age_imputation_title | knn           |                          0.809 |                        0.804 |                     -0.005 |                    0.742 |                  0.73  |               -0.012 |
| baseline__raw     | fe06__age_imputation_title | svc           |                          0.827 |                        0.829 |                      0.002 |                    0.76  |                  0.764 |                0.004 |
| baseline__raw     | fe06__age_imputation_title | decision_tree |                          0.803 |                        0.806 |                      0.003 |                    0.702 |                  0.703 |                0.001 |
| baseline__raw     | fe06__age_imputation_title | random_forest |                          0.822 |                        0.823 |                      0.001 |                    0.744 |                  0.747 |                0.003 |
| baseline__raw     | fe06__age_imputation_title | extra_trees   |                          0.804 |                        0.804 |                      0     |                    0.721 |                  0.721 |                0     |
| baseline__raw     | fe06__age_imputation_title | xgb           |                          0.826 |                        0.829 |                      0.003 |                    0.758 |                  0.761 |                0.003 |

##### Summary

| compare_group              |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:---------------------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| fe06__age_imputation_title |                     0.000857143 |                         -0.005 |                          0.003 |                         0 |                   -0.012 |                    0.004 |

</details>

#### fe07__age_imputation_title_pclass

Age contains a substantial proportion of missing values. The baseline uses median imputation, while FE06 investigated estimating missing Age values from passenger Title.

This experiment tests whether adding Pclass as additional context improves the usefulness of the imputation. Missing Age values are therefore imputed using the median Age of passengers sharing both Title and Pclass.

The grouped statistics are learned independently within each cross-validation training fold and applied to the corresponding validation fold.

<details>
<summary>Conclusion</summary>


##### Interpretation

- Verdict: mixed
- Recommended for specific models:
  - logreg: test_accuracy_mean: 0.012
    - Secondary gains:
      - test_f1_mean: 0.011


##### Conclusion

Title-and-Pclass-based Age imputation is not a generally superior replacement for median imputation, but it is a promising model-specific choice for Logistic Regression.

The experiment also demonstrates that increasing the contextual specificity of an imputation strategy can affect models very differently. More conditional imputation does not automatically produce a better representation: its value ultimately depends on how the resulting feature interacts with the model.

Logistic Regression should retain this configuration as a candidate for later model-specific feature selection.

</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group                     | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:----------------------------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | fe07__age_imputation_title_pclass | logreg        |                          0.786 |                        0.798 |                      0.012 |                    0.713 |                  0.724 |                0.011 |
| baseline__raw     | fe07__age_imputation_title_pclass | knn           |                          0.809 |                        0.799 |                     -0.01  |                    0.742 |                  0.733 |               -0.009 |
| baseline__raw     | fe07__age_imputation_title_pclass | svc           |                          0.827 |                        0.829 |                      0.002 |                    0.76  |                  0.764 |                0.004 |
| baseline__raw     | fe07__age_imputation_title_pclass | decision_tree |                          0.803 |                        0.803 |                      0     |                    0.702 |                  0.699 |               -0.003 |
| baseline__raw     | fe07__age_imputation_title_pclass | random_forest |                          0.822 |                        0.824 |                      0.002 |                    0.744 |                  0.746 |                0.002 |
| baseline__raw     | fe07__age_imputation_title_pclass | extra_trees   |                          0.804 |                        0.805 |                      0.001 |                    0.721 |                  0.722 |                0.001 |
| baseline__raw     | fe07__age_imputation_title_pclass | xgb           |                          0.826 |                        0.825 |                     -0.001 |                    0.758 |                  0.757 |               -0.001 |

##### Summary

| compare_group                     |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:----------------------------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| fe07__age_imputation_title_pclass |                     0.000857143 |                          -0.01 |                          0.012 |               0.000714286 |                   -0.009 |                    0.011 |

</details>

#### Age representation:

#### fe11__age_bin

This experiment tests whether replacing continuous Age with a discretized representation changes what the models learn.

Age is divided into bins derived from previous exploratory analysis. The bins are ordinally encoded according to their observed relationship with survival rather than chronological age, allowing the representation to emphasize survival-relevant age groups.

<details>
<summary>Conclusion</summary>


##### Interpretation

- Verdict: mixed
- Recommended for specific models:
  - decision_tree: test_accuracy_mean: 0.01
    - Secondary gains:
      - test_f1_mean: 0.02
  - random_forest: test_accuracy_mean: 0.003


##### Conclusion

Age binning is strongly model-specific rather than generally beneficial.

The representation should be retained as a candidate for Decision Tree, where it produced meaningful improvements in both accuracy and F1. Random Forest showed a smaller benefit worth retaining for comparison, while there is little evidence to prefer the binned representation for the remaining models.

The results reinforce that feature engineering can be valuable when its representation aligns with a model's inductive structure, even when it does not introduce new information.

</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group   | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:----------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | fe11__age_bin   | logreg        |                          0.786 |                        0.785 |                     -0.001 |                    0.713 |                  0.713 |                0     |
| baseline__raw     | fe11__age_bin   | knn           |                          0.809 |                        0.801 |                     -0.008 |                    0.742 |                  0.74  |               -0.002 |
| baseline__raw     | fe11__age_bin   | svc           |                          0.827 |                        0.825 |                     -0.002 |                    0.76  |                  0.759 |               -0.001 |
| baseline__raw     | fe11__age_bin   | decision_tree |                          0.803 |                        0.813 |                      0.01  |                    0.702 |                  0.722 |                0.02  |
| baseline__raw     | fe11__age_bin   | random_forest |                          0.822 |                        0.825 |                      0.003 |                    0.744 |                  0.748 |                0.004 |
| baseline__raw     | fe11__age_bin   | extra_trees   |                          0.804 |                        0.805 |                      0.001 |                    0.721 |                  0.724 |                0.003 |
| baseline__raw     | fe11__age_bin   | xgb           |                          0.826 |                        0.826 |                      0     |                    0.758 |                  0.756 |               -0.002 |

##### Summary

| compare_group   |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:----------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| fe11__age_bin   |                     0.000428571 |                         -0.008 |                           0.01 |                0.00314286 |                   -0.002 |                     0.02 |

</details>

#### Age representation combination

#### cb01__age_and_bins

This experiment combines continuous Age with the ordinal Age_bin representation tested in FE11.

Rather than asking whether Age bins provide a better replacement for continuous Age, this experiment tests whether the two representations provide complementary information when available simultaneously.

It also investigates whether the effect of a feature representation can be inferred from its performance in isolation, or whether interactions between alternative representations need to be evaluated directly.

<details>
<summary>Conclusion</summary>


##### Interpretation

- Verdict: mixed
- Recommended for specific models:
  - logreg: test_accuracy_mean: 0.008
  - random_forest: test_accuracy_mean: 0.003
  - extra_trees: test_accuracy_mean: 0.014
    - Secondary gains:
      - test_f1_mean: 0.022


##### Conclusion

Continuous Age and Age_bin should not be treated as interchangeable representations. Their usefulness depends both on the model and on whether they are used independently or together.

Extra Trees is the strongest example of complementarity: Age_bin alone provides little benefit, while combining it with continuous Age produces substantial improvements in both accuracy and F1. Logistic Regression shows a similar, though smaller, pattern.

Decision Tree shows the opposite behavior, benefiting from Age_bin as a replacement for continuous Age but not from their combination. This supports retaining Age_bin alone as the preferred Age representation for Decision Tree.

The experiment demonstrates that the value of engineered representations cannot always be predicted from their isolated performance. Alternative representations that appear redundant independently may become useful when combined, while representations that perform well alone may lose their advantage when the original feature is restored.

</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group      | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:-------------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | cb01__age_and_bins | logreg        |                          0.786 |                        0.794 |                      0.008 |                    0.713 |                  0.722 |                0.009 |
| baseline__raw     | cb01__age_and_bins | knn           |                          0.809 |                        0.802 |                     -0.007 |                    0.742 |                  0.734 |               -0.008 |
| baseline__raw     | cb01__age_and_bins | svc           |                          0.827 |                        0.828 |                      0.001 |                    0.76  |                  0.764 |                0.004 |
| baseline__raw     | cb01__age_and_bins | decision_tree |                          0.803 |                        0.803 |                      0     |                    0.702 |                  0.702 |                0     |
| baseline__raw     | cb01__age_and_bins | random_forest |                          0.822 |                        0.825 |                      0.003 |                    0.744 |                  0.748 |                0.004 |
| baseline__raw     | cb01__age_and_bins | extra_trees   |                          0.804 |                        0.818 |                      0.014 |                    0.721 |                  0.743 |                0.022 |
| baseline__raw     | cb01__age_and_bins | xgb           |                          0.826 |                        0.827 |                      0.001 |                    0.758 |                  0.761 |                0.003 |

##### Summary

| compare_group      |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:-------------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| cb01__age_and_bins |                      0.00285714 |                         -0.007 |                          0.014 |                0.00485714 |                   -0.008 |                    0.022 |

</details>


#### cb02__age_imputed_title_and_bins

This experiment combines title-based Age imputation from FE06 with the continuous-and-binned Age representation explored in CB01.

Missing Age values are first imputed using the median Age of passengers sharing the same Title. The resulting Age is then retained as a continuous feature while also being transformed into the ordinal Age_bin representation.

This tests whether a more contextual Age estimate changes the usefulness of combining continuous and discretized representations.

<details>
<summary>Conclusion</summary>


##### Interpretation

- Verdict: mixed
- Recommended for specific models:
  - logreg: test_accuracy_mean: 0.005
  - svc: test_accuracy_mean: 0.004
  - decision_tree: test_accuracy_mean: 0.003
  - random_forest: test_accuracy_mean: 0.005
  - extra_trees: test_accuracy_mean: 0.018
    - Secondary gains:
      - test_f1_mean: 0.027


#### Conclusion

Title-imputed continuous Age combined with Age_bin is a strong model-specific representation, particularly for Extra Trees, where it produces the best Age-related improvement observed so far.

Random Forest and SVC also benefit, though more modestly. For KNN, the combination remains detrimental and should not be retained.

The experiment further demonstrates that feature transformations should not be evaluated only in isolation. Neither Age binning nor title-based imputation independently predicts the substantial Extra Trees improvement produced when the representations are combined.

</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group                    | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:---------------------------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | cb02__age_imputed_title_and_bins | logreg        |                          0.786 |                        0.791 |                      0.005 |                    0.713 |                  0.716 |                0.003 |
| baseline__raw     | cb02__age_imputed_title_and_bins | knn           |                          0.809 |                        0.802 |                     -0.007 |                    0.742 |                  0.729 |               -0.013 |
| baseline__raw     | cb02__age_imputed_title_and_bins | svc           |                          0.827 |                        0.831 |                      0.004 |                    0.76  |                  0.767 |                0.007 |
| baseline__raw     | cb02__age_imputed_title_and_bins | decision_tree |                          0.803 |                        0.806 |                      0.003 |                    0.702 |                  0.703 |                0.001 |
| baseline__raw     | cb02__age_imputed_title_and_bins | random_forest |                          0.822 |                        0.827 |                      0.005 |                    0.744 |                  0.753 |                0.009 |
| baseline__raw     | cb02__age_imputed_title_and_bins | extra_trees   |                          0.804 |                        0.822 |                      0.018 |                    0.721 |                  0.748 |                0.027 |
| baseline__raw     | cb02__age_imputed_title_and_bins | xgb           |                          0.826 |                        0.827 |                      0.001 |                    0.758 |                  0.759 |                0.001 |

##### Summary

| compare_group                    |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:---------------------------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| cb02__age_imputed_title_and_bins |                      0.00414286 |                         -0.007 |                          0.018 |                     0.005 |                   -0.013 |                    0.027 |

</details>

#### cb03__age_imputed_title_pclass_and_bins

This experiment combines Title-and-Pclass-based Age imputation from FE07 with the continuous-and-binned Age representation explored in the previous combination experiments.

Missing Age values are estimated from passengers sharing both Title and Pclass. The resulting Age is retained as a continuous feature while also being transformed into the ordinal Age_bin representation.

This tests whether combining a more context-specific Age estimate with multiple representations provides additional predictive value.

<details>
<summary>Conclusion</summary>


##### Interpretation

- Verdict: mixed
- Recommended for specific models:
  - logreg: test_accuracy_mean: 0.02
    - Secondary gains:
      - test_f1_mean: 0.022
  - svc: test_accuracy_mean: 0.004
  - random_forest: test_accuracy_mean: 0.006
    - Secondary gains:
      - test_f1_mean: 0.01
  - extra_trees: test_accuracy_mean: 0.016
    - Secondary gains:
      - test_f1_mean: 0.026


##### Conclusion

Title-and-Pclass-imputed Age combined with Age_bin is a strong model-specific Age representation, particularly for Logistic Regression, where it produces the best Age-related result observed so far.

Extra Trees also benefits substantially from the combined representation, reinforcing the evidence that continuous and ordinal Age provide complementary predictive structure for this model. Random Forest and SVC show smaller positive effects.

The experiment further demonstrates that increasing preprocessing complexity is not universally beneficial: the same representation that substantially helps Logistic Regression and Extra Trees is detrimental to KNN and provides no advantage to Decision Tree or XGBoost.

</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group                           | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:----------------------------------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | cb03__age_imputed_title_pclass_and_bins | logreg        |                          0.786 |                        0.806 |                      0.02  |                    0.713 |                  0.735 |                0.022 |
| baseline__raw     | cb03__age_imputed_title_pclass_and_bins | knn           |                          0.809 |                        0.798 |                     -0.011 |                    0.742 |                  0.73  |               -0.012 |
| baseline__raw     | cb03__age_imputed_title_pclass_and_bins | svc           |                          0.827 |                        0.831 |                      0.004 |                    0.76  |                  0.767 |                0.007 |
| baseline__raw     | cb03__age_imputed_title_pclass_and_bins | decision_tree |                          0.803 |                        0.803 |                      0     |                    0.702 |                  0.699 |               -0.003 |
| baseline__raw     | cb03__age_imputed_title_pclass_and_bins | random_forest |                          0.822 |                        0.828 |                      0.006 |                    0.744 |                  0.754 |                0.01  |
| baseline__raw     | cb03__age_imputed_title_pclass_and_bins | extra_trees   |                          0.804 |                        0.82  |                      0.016 |                    0.721 |                  0.747 |                0.026 |
| baseline__raw     | cb03__age_imputed_title_pclass_and_bins | xgb           |                          0.826 |                        0.824 |                     -0.002 |                    0.758 |                  0.756 |               -0.002 |

##### Summary

| compare_group                           |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:----------------------------------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| cb03__age_imputed_title_pclass_and_bins |                      0.00471429 |                         -0.011 |                           0.02 |                0.00685714 |                   -0.012 |                    0.026 |

</details>

#### Accidental Fare ablation review

<details>
<summary>Ablation details</summary>

A configuration review found that Fare had been unintentionally omitted from several historical Age experiments. The affected experiments were corrected, and the corrected configurations are used as the canonical Age experiments.

Because the original configurations differ from their corrected counterparts specifically through the absence of Fare, they were retained as explicit ablation experiments. This converts the accidental runs into controlled comparisons that can be used to examine Fare's marginal contribution under different Age representations.

Four Age configurations are represented:

- continuous Age combined with Age_bin;
- Title-imputed Age combined with Age_bin;
- Title-and-Pclass-imputed Age combined with Age_bin;
- Age_bin replacing continuous Age.

Together, these experiments test whether Fare's usefulness remains stable as the representation of Age changes.

**Accuracy effect of removing Fare**

| Model               |      AB01 |      AB02 |      AB03 |      AB04 | Pattern                                               |
| ------------------- | --------: | --------: | --------: | --------: | ----------------------------------------------------- |
| Logistic Regression |     +.001 |     +.001 |     -.004 |     -.002 | Small, context-dependent                              |
| KNN                 |     -.007 |     +.004 | **+.015** |     +.009 | Highly context-dependent; removal increasingly useful |
| SVC                 |      .000 |     +.001 |      .000 |     +.004 | Mostly insensitive                                    |
| Decision Tree       |     +.004 |      .000 |     +.002 |     -.004 | Small accuracy effects                                |
| Random Forest       | **+.007** |     +.002 |     +.006 | **+.008** | **Consistently benefits from removal**                |
| Extra Trees         |     -.001 | **-.005** |     -.001 | **+.014** | Strong representation interaction                     |
| XGBoost             | **-.007** | **+.008** |      .000 |     +.001 | Highly context-dependent                              |

**F1 effect of removing Fare**

| Model               |      AB01 |      AB02 |      AB03 |      AB04 | Pattern                                |
| ------------------- | --------: | --------: | --------: | --------: | -------------------------------------- |
| Logistic Regression |      .000 |     +.002 |     -.005 |     -.003 | Small/context-dependent                |
| KNN                 | **-.016** |     -.002 |     +.007 |     -.003 | Context-dependent                      |
| SVC                 |     -.002 |      .000 |     -.001 |     +.005 | Mostly insensitive                     |
| Decision Tree       | **+.017** | **+.011** | **+.015** |      .000 | Removal helps combinations             |
| Random Forest       | **+.012** |     +.001 | **+.008** | **+.011** | **Consistently benefits from removal** |
| Extra Trees         |      .000 |     -.006 |     -.001 | **+.013** | Strong representation interaction      |
| XGBoost             | **-.017** |     +.007 |     -.008 |     -.004 | Highly context-dependent               |


#### Fare ablation conclusion

Fare's contribution is strongly dependent on both the model and the surrounding Age representation. Removing Fare does not produce a universal improvement or deterioration; instead, several models show distinct and repeatable interactions.

Random Forest shows the clearest consistent pattern. Removing Fare improves accuracy across all four Age configurations and either improves or preserves F1, with several configurations producing meaningful gains in both metrics. This provides sufficient evidence to justify explicitly testing Fare removal from the eventual Random Forest final candidate.

Extra Trees exhibits a strong representation interaction. Fare is neutral or beneficial when continuous Age and Age_bin are available together, but becomes substantially detrimental when Age_bin replaces continuous Age. This suggests that Fare's marginal contribution depends on how other continuous and ordinal information is represented rather than being inherently useful or harmful to the model.

Decision Tree shows a different interaction. Removing Fare consistently improves F1 when continuous and binned Age are combined, but provides no benefit when Age_bin replaces continuous Age. Since the latter representation already performs substantially better for Decision Tree, Fare removal is not currently indicated for its preferred Age configuration.

Logistic Regression and SVC are comparatively insensitive to Fare removal across these experiments, while KNN and XGBoost show context-dependent changes that do not support a general inclusion or exclusion rule.

Overall, these ablations reinforce that the marginal value of a feature cannot be evaluated independently of the surrounding representation or model. Fare contains predictive information, but whether that information improves generalization depends on what alternative and overlapping structure is already available to the estimator.

</details>

#### Overall conclusion

Age proved to be one of the richest features investigated, involving two distinct feature-engineering questions: how missing Age values should be estimated and how Age should be represented to each model.

More contextual imputation did not provide a universal improvement. Title-based imputation was mostly neutral, while adding Pclass produced a substantial improvement for Logistic Regression but little or no additional benefit for several other models. This indicates that a more specific imputation strategy should not automatically be considered a better representation simply because it uses additional information.

The representation experiments revealed stronger model-specific differences. Replacing continuous Age with the ordinal Age_bin representation produced a substantial improvement for Decision Tree, but little benefit for most other models. Conversely, retaining continuous Age alongside Age_bin produced substantial gains for Extra Trees and Logistic Regression under suitable imputation strategies. Extra Trees was particularly notable: neither Age binning nor contextual imputation was especially useful independently, yet their combination with continuous Age produced some of the strongest Age-related improvements observed.

KNN showed the opposite pattern. Every investigated Age transformation reduced its performance relative to the baseline, suggesting that the engineered representations tested here are poorly suited to its distance-based decision process.

The Fare ablations further demonstrated that the usefulness of an Age representation cannot always be separated from the surrounding feature set. Random Forest consistently improved when Fare was removed from the tested Age configurations, while Extra Trees and Decision Tree showed interactions dependent on whether continuous and binned Age were provided together.

Overall, there is no universally optimal treatment of Age. Its usefulness depends not only on the information contained in the transformation, but on how that representation interacts with the inductive behavior of the model and with other available features.

#### Findings

- More contextual Age imputation is not universally better. Title-based imputation produced mostly small effects, while Title + Pclass imputation was particularly beneficial to Logistic Regression but neutral or detrimental to some other models.

- Age binning is strongly model-dependent rather than generally beneficial to tree models. Decision Tree clearly benefited from replacing continuous Age with Age_bin, while Random Forest and Extra Trees showed only small improvements from binning alone.

- Multiple representations can be complementary even when neither transformation is particularly useful independently. This was clearest for Extra Trees, where continuous Age combined with Age_bin produced substantial gains despite little benefit from Age binning or contextual imputation alone.

- Logistic Regression benefited from explicit Age structure. Its strongest Age result came from combining Title + Pclass imputation with continuous and ordinal Age representations, suggesting that explicitly engineered structure can expose relationships that the linear model cannot represent as easily from raw Age alone.

- Decision Tree favored simplification rather than representation multiplicity. Age_bin alone produced its strongest Age result, while restoring continuous Age alongside it removed that advantage.

- KNN consistently responded negatively to the investigated Age engineering. All reviewed Age transformations reduced performance, making raw Age the strongest current choice for this model.

- Feature effects depend on surrounding features as well as the model. Fare ablation showed repeatable model-specific interactions, particularly for Random Forest, Decision Tree, and Extra Trees.

#### Current recommendation

- Logistic Regression
  - Use Title + Pclass-imputed Age together with Age_bin (CB03).
  - This produced the strongest Age-related result for Logistic Regression: +0.020 accuracy and +0.022 F1.
  - Both the contextual imputation and alternative Age representation appear useful in combination.

- SVC
  - Use Title-imputed Age together with Age_bin (CB02), although the benefit is modest.
  - CB02 and CB03 both reached +0.004 accuracy and +0.007 F1, so the simpler Title-based variant is preferable unless later feature combinations change the result.
  - Age engineering appears useful but not particularly important to SVC.

- Decision Tree
  - Replace continuous Age with Age_bin (FE11).
  - This produced +0.010 accuracy and +0.020 F1, clearly outperforming the combined Age representations.
  - Decision Tree appears to benefit from the simplified ordinal representation rather than having continuous and binned Age simultaneously.

- Random Forest
  - Current Age candidate: Title + Pclass-imputed Age together with Age_bin (CB03).
  - CB03 produced +0.006 accuracy and +0.010 F1, stronger than corrected FE11 and the other canonical Age experiments.
  - However, Fare ablations consistently improved Random Forest, so the preferred Age representation should be reevaluated with and without Fare during final-model construction.

- Extra Trees
  - Use Title-imputed Age together with Age_bin (CB02).
  - CB02 produced the strongest canonical Age result at +0.018 accuracy and +0.027 F1.
  - CB03 was very close (+0.016/+0.026), but adding Pclass to the imputation provides no advantage, making CB02 the simpler choice.
  - The evidence strongly favors retaining both continuous and ordinal Age representations rather than either alone.

- KNN
  - Retain baseline Age processing.
  - Every investigated Age transformation reduced performance relative to baseline.
  - There is currently no evidence that additional Age engineering benefits KNN.

- XGBoost
  - Retain baseline Age processing for now.
  - None of the Age transformations produced a convincing improvement, and several were slightly detrimental.
  - Age engineering therefore has low priority for XGBoost unless interactions with later final-model features justify reconsideration.

#### Open questions

- Why does Logistic Regression benefit so strongly from Title + Pclass Age imputation when most other models do not?

  - Is the imputation exposing a relationship that is easier for the linear decision boundary to exploit?

- Why does Decision Tree strongly prefer Age_bin alone, while Extra Trees benefits from continuous and binned Age together?

  - Is the manually engineered threshold structure conserving the constrained Decision Tree's splitting capacity, while Extra Trees benefits from having multiple candidate representations available?

- Why does KNN consistently deteriorate under Age engineering?

  - Does adding correlated or discretized Age representations distort the distance space or effectively overweight Age-related information?

- Would learned Age bins outperform the manually designed survival-informed bins?

- Would other nonlinear representations—such as splines, quantile bins, or other continuous transformations—provide the benefits of Age binning without discarding within-bin information?

- Imputation-quality experiment: mask a subset of known Age values and directly compare median, Title, and Title + Pclass imputation error.

  - This would separate better Age estimation from better downstream survival prediction.

- Final-model Fare ablation for Random Forest: compare the final RF candidate with and without Fare. Removing Fare improved RF accuracy across all four Age ablations and frequently improved F1 as well.

- Conditional Fare ablation for Extra Trees: if the final Extra Trees model retains the continuous + binned Age representation, test Fare removal again rather than extrapolating from Age_bin alone. The current ablations show that Fare's effect reverses depending on the Age representation.

#### Practical takeaway

Age demonstrated that feature engineering is not simply a process of creating increasingly informative versions of a variable. The same underlying information can become more or less useful depending on how it is represented, which model receives it, and which other features are available.

More contextual imputation helped some models but not others; discretization strongly benefited Decision Tree but was largely ineffective by itself for Extra Trees; and combining continuous and ordinal representations produced substantial gains for Logistic Regression and Extra Trees while consistently hurting KNN.

Therefore, feature transformations should be treated as model-dependent representations rather than universal improvements to the data. Evaluate transformations individually, test potentially complementary representations together, and verify important interactions with the surrounding feature set before selecting the final configuration.

---

### Ticket

#### Hypothesis
`Ticket` may contain information about passengers travelling as part of the same
group. A `TicketGroupSize` feature was therefore created by counting passengers
sharing the same ticket.

#### Prediction context

Unlike most engineered features in this study, however, `TicketGroupSize` is
population-dependent: its value changes according to which other passengers
are available when the feature is constructed.

For example, a passenger belonging to a four-person ticket group may appear to
have a group size of one if the other members are absent from the population
used to construct the feature. This makes the information boundary used to
calculate `TicketGroupSize` part of the feature's meaning.

To investigate this, three strategies were compared:

- **Batch context:** group size is calculated independently from the rows in
  each transformed batch. During cross-validation, training and validation
  folds therefore observe their own ticket groups independently.

- **Fitted:** ticket counts are learned from the training fold and mapped onto
  validation rows. Tickets not observed during fitting are treated as singleton
  groups (`TicketGroupSize = 1`).

- **Full prediction context:** ticket counts are calculated using the complete
  feature-only population available at prediction time. For this Titanic case
  study, this consists of the training population together with the supplied
  prediction/test population. No target information from the prediction
  population is used.

<details>
<summary>Comparison of TicketGroupSize strategies</summary>

| Model | Batch ΔAcc | Batch ΔF1 | Fitted ΔAcc | Fitted ΔF1 | Full context ΔAcc | Full context ΔF1 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | +0.003 | +0.003 | +0.001 | 0.000 | -0.003 | -0.003 |
| KNN | -0.010 | -0.014 | 0.000 | -0.001 | 0.000 | +0.005 |
| SVC | -0.003 | 0.000 | +0.004 | +0.007 | +0.006 | +0.012 |
| Decision Tree | -0.002 | +0.004 | +0.002 | +0.007 | +0.005 | +0.014 |
| Random Forest | -0.012 | -0.011 | -0.006 | -0.004 | -0.006 | -0.005 |
| Extra Trees | -0.007 | -0.006 | -0.002 | +0.001 | +0.002 | +0.004 |
| XGBoost | -0.001 | 0.000 | 0.000 | +0.001 | -0.004 | -0.004 |

</details>

<details>
<summary>Individual experiment results</summary>

#### fe09__ticket_group_size_batch
<details>
<summary>Conclusion</summary>


##### Interpretation

- Verdict: mixed
- Recommended for specific models:
  - logreg: test_accuracy_mean: 0.003

</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group                 | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:------------------------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | fe09__ticket_group_size_batch | logreg        |                          0.786 |                        0.789 |                      0.003 |                    0.713 |                  0.716 |                0.003 |
| baseline__raw     | fe09__ticket_group_size_batch | knn           |                          0.809 |                        0.799 |                     -0.01  |                    0.742 |                  0.728 |               -0.014 |
| baseline__raw     | fe09__ticket_group_size_batch | svc           |                          0.827 |                        0.824 |                     -0.003 |                    0.76  |                  0.76  |                0     |
| baseline__raw     | fe09__ticket_group_size_batch | decision_tree |                          0.803 |                        0.801 |                     -0.002 |                    0.702 |                  0.706 |                0.004 |
| baseline__raw     | fe09__ticket_group_size_batch | random_forest |                          0.822 |                        0.81  |                     -0.012 |                    0.744 |                  0.733 |               -0.011 |
| baseline__raw     | fe09__ticket_group_size_batch | extra_trees   |                          0.804 |                        0.797 |                     -0.007 |                    0.721 |                  0.715 |               -0.006 |
| baseline__raw     | fe09__ticket_group_size_batch | xgb           |                          0.826 |                        0.825 |                     -0.001 |                    0.758 |                  0.758 |                0     |

##### Summary

| compare_group                 |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:------------------------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| fe09__ticket_group_size_batch |                     -0.00457143 |                         -0.012 |                          0.003 |               -0.00342857 |                   -0.014 |                    0.004 |

</details>

#### fe09__ticket_group_size_fitted

<details>
<summary>Conclusion</summary>


##### Interpretation

- Verdict: mixed
- Recommended for specific models:
  - svc: test_accuracy_mean: 0.004

</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group                  | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:-------------------------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | fe09__ticket_group_size_fitted | logreg        |                          0.786 |                        0.787 |                      0.001 |                    0.713 |                  0.713 |                0     |
| baseline__raw     | fe09__ticket_group_size_fitted | knn           |                          0.809 |                        0.809 |                      0     |                    0.742 |                  0.741 |               -0.001 |
| baseline__raw     | fe09__ticket_group_size_fitted | svc           |                          0.827 |                        0.831 |                      0.004 |                    0.76  |                  0.767 |                0.007 |
| baseline__raw     | fe09__ticket_group_size_fitted | decision_tree |                          0.803 |                        0.805 |                      0.002 |                    0.702 |                  0.709 |                0.007 |
| baseline__raw     | fe09__ticket_group_size_fitted | random_forest |                          0.822 |                        0.816 |                     -0.006 |                    0.744 |                  0.74  |               -0.004 |
| baseline__raw     | fe09__ticket_group_size_fitted | extra_trees   |                          0.804 |                        0.802 |                     -0.002 |                    0.721 |                  0.722 |                0.001 |
| baseline__raw     | fe09__ticket_group_size_fitted | xgb           |                          0.826 |                        0.826 |                      0     |                    0.758 |                  0.759 |                0.001 |

##### Summary

| compare_group                  |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:-------------------------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| fe09__ticket_group_size_fitted |                    -0.000142857 |                         -0.006 |                          0.004 |                0.00157143 |                   -0.004 |                    0.007 |

</details>

#### fe09__ticket_group_size_full_context

<details>
<summary>Conclusion</summary>


##### Interpretation

- Verdict: mixed
- Recommended for specific models:
  - svc: test_accuracy_mean: 0.006
    - Secondary gains:
      - test_f1_mean: 0.012
  - decision_tree: test_accuracy_mean: 0.005
    - Secondary gains:
      - test_f1_mean: 0.014

</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group                        | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:-------------------------------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | fe09__ticket_group_size_full_context | logreg        |                          0.786 |                        0.783 |                     -0.003 |                    0.713 |                  0.71  |               -0.003 |
| baseline__raw     | fe09__ticket_group_size_full_context | knn           |                          0.809 |                        0.809 |                      0     |                    0.742 |                  0.747 |                0.005 |
| baseline__raw     | fe09__ticket_group_size_full_context | svc           |                          0.827 |                        0.833 |                      0.006 |                    0.76  |                  0.772 |                0.012 |
| baseline__raw     | fe09__ticket_group_size_full_context | decision_tree |                          0.803 |                        0.808 |                      0.005 |                    0.702 |                  0.716 |                0.014 |
| baseline__raw     | fe09__ticket_group_size_full_context | random_forest |                          0.822 |                        0.816 |                     -0.006 |                    0.744 |                  0.739 |               -0.005 |
| baseline__raw     | fe09__ticket_group_size_full_context | extra_trees   |                          0.804 |                        0.806 |                      0.002 |                    0.721 |                  0.725 |                0.004 |
| baseline__raw     | fe09__ticket_group_size_full_context | xgb           |                          0.826 |                        0.822 |                     -0.004 |                    0.758 |                  0.754 |               -0.004 |

##### Summary

| compare_group                        |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:-------------------------------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| fe09__ticket_group_size_full_context |                               0 |                         -0.006 |                          0.006 |                0.00328571 |                   -0.005 |                    0.014 |

</details>

</details>

#### Interpretation

The usefulness of `TicketGroupSize` depends substantially on how its population
context is defined.

The batch-context representation is generally the weakest. It reduces mean
accuracy and F1 across the tested models, with particularly negative effects
for KNN, Random Forest, and Extra Trees. This suggests that independently
fragmenting ticket groups between transformed batches produces a representation
that is poorly aligned with the underlying group information.

The fitted representation largely removes this penalty. Most models remain
close to baseline, while SVC improves by +0.004 accuracy and +0.007 F1 and
Decision Tree improves by +0.002 accuracy and +0.007 F1. This indicates that
TicketGroupSize can contain useful predictive information even under an
inductive setting, although its benefit remains model-specific.

Full prediction context produces the strongest useful effects. SVC improves by
+0.006 accuracy and +0.012 F1, while Decision Tree improves by +0.005 accuracy
and +0.014 F1. Extra Trees and KNN also show small F1 improvements. Logistic
Regression, Random Forest, and XGBoost instead perform worse than baseline,
showing that a more complete group representation does not make the feature
universally beneficial.

For SVC and Decision Tree in particular, performance improves progressively
from batch to fitted to full-context representations. This supports the
interpretation that these models can exploit ticket-group information, but
that the quality and completeness of the group representation matter.

#### Ticket groups vs family groups

`TicketGroupSize` was initially expected to behave similarly to the engineered
family features, since both can act as proxies for the number of passengers
travelling together. Their observed model effects, however, differ substantially.

<details>
<summary>Family features vs full-context TicketGroupSize</summary>

| Model | Family ΔAcc | Family ΔF1 | Ticket ΔAcc | Ticket ΔF1 |
|---|---:|---:|---:|---:|
| Logistic Regression | +0.004 | +0.006 | -0.003 | -0.003 |
| KNN | -0.008 | -0.009 | 0.000 | +0.005 |
| SVC | +0.001 | +0.003 | +0.006 | +0.012 |
| Decision Tree | +0.004 | +0.012 | +0.005 | +0.014 |
| Random Forest | -0.003 | -0.001 | -0.006 | -0.005 |
| Extra Trees | +0.002 | +0.005 | +0.002 | +0.004 |
| XGBoost | +0.001 | +0.003 | -0.004 | -0.004 |

</details>




Although the two representations overlap conceptually, the contrasting model
responses indicate that they are not interchangeable proxies. Family features
describe the passenger's recorded family structure (`SibSp` and `Parch`),
whereas shared tickets describe a different grouping relationship. The latter
may capture travelling groups that do not correspond directly to the recorded
family unit.

This distinction is especially visible for Logistic Regression and SVC:
family features improve Logistic Regression while full-context TicketGroupSize
hurts it, whereas SVC benefits considerably more from TicketGroupSize than from
the family representation.

The comparison therefore suggests that family structure and ticket-group
structure provide partially distinct information about passenger relationships
rather than alternative measurements of the same underlying feature.

#### Conclusion

`TicketGroupSize` is a useful example of a relational feature whose meaning
depends on the population available when it is constructed.

Batch-local construction is generally unreliable because ticket groups are
fragmented by the evaluation batches. Fitted counts provide a valid inductive
alternative and modest model-specific gains, while complete prediction context
can strengthen the signal when that population is legitimately available.

For this dataset, SVC and Decision Tree benefit most from a more complete
ticket-group representation. The feature remains detrimental or neutral for
several other models, so it should be selected according to both the model and
the intended prediction context rather than treated as a universally useful
engineered feature.

Full-context results should also be interpreted specifically under the assumed
deployment setting: they represent performance when the complete feature-only
prediction population is available, rather than ordinary prediction of
independent future observations.

#### Findings

- `TicketGroupSize` is strongly dependent on the population used to construct it. The three context strategies produced meaningfully different model behavior despite representing the same underlying feature concept.
- Batch-local `TicketGroupSize` was generally detrimental, with mean changes of -0.0046 accuracy and -0.0034 F1. Fragmenting ticket groups between independently transformed batches appears to weaken the representation.
- Fitted `TicketGroupSize` was substantially more stable, remaining near baseline overall while providing useful gains for SVC (+0.004 accuracy, +0.007 F1) and smaller gains for Decision Tree (+0.002 accuracy, +0.007 F1).
- Full-context `TicketGroupSize` produced the strongest model-specific gains, particularly for SVC (+0.006 accuracy, +0.012 F1) and Decision Tree (+0.005 accuracy, +0.014 F1).
- For SVC and Decision Tree, performance improved progressively from batch → fitted → full context, suggesting that these models benefit from increasingly complete ticket-group information.
- More complete context does not make `TicketGroupSize` universally useful. Full context remained detrimental for Logistic Regression, Random Forest, and XGBoost.
- `TicketGroupSize` and the engineered family representation are not interchangeable proxies. Their contrasting effects, particularly for Logistic Regression and SVC, indicate that ticket groups and recorded family groups capture partially distinct passenger relationships.

#### Hypotheses

- Batch-local counting weakens `TicketGroupSize` because the same underlying travel group can receive different representations depending on how its members are distributed between batches.
- Fitted counting preserves a more stable historical group signal, explaining why it removes much of the degradation observed with batch-local counting.
- Full prediction context provides the most complete representation of the actual ticket groups and may therefore expose relational structure that is partially lost under fitted or batch-local strategies.
- SVC and Decision Tree may be particularly sensitive to the quality of this group representation, allowing them to exploit TicketGroupSize once the signal becomes sufficiently stable.
- FamilySize and TicketGroupSize likely represent different forms of social structure: FamilySize describes recorded family relationships, while TicketGroupSize more broadly represents a shared travel/booking group. Their overlap is therefore only partial.
- The usefulness of full-context TicketGroupSize may propagate more strongly into features that mathematically depend on it, particularly `Fare/TicketGroupSize`, where an incomplete group count directly changes the scale of the resulting feature.

#### Current recommendation

- Do not use batch-local `TicketGroupSize` as the preferred representation. Its overall behavior is unstable and generally worse than the alternatives.
- Keep fitted `TicketGroupSize` as the default inductive representation when predictions must generalize to observations without access to the complete prediction population.
- Consider full-context `TicketGroupSize` when the complete feature-only prediction population is legitimately available. Its results are especially promising for SVC and Decision Tree, but should be interpreted specifically under this context-aware deployment assumption.
- Do not treat TicketGroupSize as a replacement for FamilySize. The two representations appear to capture complementary rather than equivalent relationship information.
- Carry all three TicketGroupSize strategies into the `Fare/TicketGroupSize` investigation to test how context semantics propagate through a derived ratio.
- Defer testing FamilySize and TicketGroupSize together until model-specific feature selection provides a reason to investigate their potential complementarity.

---

### Fare

`Fare` may not represent an individual passenger's effective fare. Multiple
passengers travelling together may share a booking or ticket, making the raw
value partly dependent on group structure.

Two previously engineered group representations provide different ways to
estimate this structure:

- `FamilySize` represents the passenger's recorded family group.
- `TicketGroupSize` represents passengers sharing the same ticket.

The Ticket investigation showed that these representations are not
interchangeable and that `TicketGroupSize` additionally depends on the
population context used to construct it.

The Fare investigation therefore evaluates three related questions:

1. Can group-normalized Fare provide a useful alternative to raw `Fare`?
2. Are raw and normalized Fare complementary?
3. Can Family- and Ticket-normalized Fare provide complementary representations
   when used together?

For Ticket-based normalization, the batch, fitted, and full-prediction-context
strategies are evaluated separately.

---

#### Normalized Fare

Raw `Fare` was replaced by a normalized Fare calculated using either
`FamilySize` or `TicketGroupSize`.

Because an incomplete TicketGroupSize changes the denominator rather than
merely the value of an independent feature, differences between Ticket context
strategies may propagate into the meaning and scale of the resulting Fare
representation.

<details>
<summary>Comparison of normalized Fare representations</summary>

| Model | Fare/Family ΔAcc | ΔF1 | Fare/Ticket Batch ΔAcc | ΔF1 | Fitted ΔAcc | ΔF1 | Full Context ΔAcc | ΔF1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | +0.003 | +0.004 | +0.001 | +0.002 | +0.002 | +0.003 | +0.003 | +0.004 |
| KNN | -0.005 | -0.007 | -0.004 | -0.008 | -0.004 | -0.008 | +0.011 | +0.013 |
| SVC | -0.001 | -0.001 | -0.005 | -0.008 | -0.001 | 0.000 | 0.000 | +0.001 |
| Decision Tree | +0.004 | +0.009 | -0.011 | +0.004 | -0.007 | +0.005 | -0.001 | +0.012 |
| Random Forest | -0.006 | -0.012 | -0.013 | -0.012 | -0.004 | -0.003 | +0.001 | -0.002 |
| Extra Trees | +0.002 | +0.001 | -0.005 | -0.004 | 0.000 | +0.001 | +0.001 | -0.001 |
| XGBoost | -0.003 | -0.006 | -0.015 | -0.020 | -0.006 | -0.009 | +0.001 | +0.002 |

</details>


<details>
<summary>Comparison of normalized Fare representations</summary>

| Model | Fare/Family ΔAcc | ΔF1 | Fare/Ticket Batch ΔAcc | ΔF1 | Fitted ΔAcc | ΔF1 | Full Context ΔAcc | ΔF1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | +0.003 | +0.004 | +0.001 | +0.002 | +0.002 | +0.003 | +0.003 | +0.004 |
| KNN | -0.005 | -0.007 | -0.004 | -0.008 | -0.004 | -0.008 | +0.011 | +0.013 |
| SVC | -0.001 | -0.001 | -0.005 | -0.008 | -0.001 | 0.000 | 0.000 | +0.001 |
| Decision Tree | +0.004 | +0.009 | -0.011 | +0.004 | -0.007 | +0.005 | -0.001 | +0.012 |
| Random Forest | -0.006 | -0.012 | -0.013 | -0.012 | -0.004 | -0.003 | +0.001 | -0.002 |
| Extra Trees | +0.002 | +0.001 | -0.005 | -0.004 | 0.000 | +0.001 | +0.001 | -0.001 |
| XGBoost | -0.003 | -0.006 | -0.015 | -0.020 | -0.006 | -0.009 | +0.001 | +0.002 |

</details>


<details>
<summary>Individual experiment results</summary>

#### fe08__fare_per_family_member

<details>
<summary>Conclusion</summary>


##### Interpretation

- Verdict: mixed
- Recommended for specific models:
  - logreg: test_accuracy_mean: 0.003
  - decision_tree: test_accuracy_mean: 0.004


</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group                | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:-----------------------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | fe08__fare_per_family_member | logreg        |                          0.786 |                        0.789 |                      0.003 |                    0.713 |                  0.717 |                0.004 |
| baseline__raw     | fe08__fare_per_family_member | knn           |                          0.809 |                        0.804 |                     -0.005 |                    0.742 |                  0.735 |               -0.007 |
| baseline__raw     | fe08__fare_per_family_member | svc           |                          0.827 |                        0.826 |                     -0.001 |                    0.76  |                  0.759 |               -0.001 |
| baseline__raw     | fe08__fare_per_family_member | decision_tree |                          0.803 |                        0.807 |                      0.004 |                    0.702 |                  0.711 |                0.009 |
| baseline__raw     | fe08__fare_per_family_member | random_forest |                          0.822 |                        0.816 |                     -0.006 |                    0.744 |                  0.732 |               -0.012 |
| baseline__raw     | fe08__fare_per_family_member | extra_trees   |                          0.804 |                        0.806 |                      0.002 |                    0.721 |                  0.722 |                0.001 |
| baseline__raw     | fe08__fare_per_family_member | xgb           |                          0.826 |                        0.823 |                     -0.003 |                    0.758 |                  0.752 |               -0.006 |

##### Summary

| compare_group                |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:-----------------------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| fe08__fare_per_family_member |                    -0.000857143 |                         -0.006 |                          0.004 |               -0.00171429 |                   -0.012 |                    0.009 |

</details>


#### fe10__fare_per_ticket_member_batch

<details>
<summary>Conclusion</summary>


##### Interpretation

- Verdict: model_specific_negative
- Recommended for specific models:

</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group                      | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:-----------------------------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | fe10__fare_per_ticket_member_batch | logreg        |                          0.786 |                        0.787 |                      0.001 |                    0.713 |                  0.715 |                0.002 |
| baseline__raw     | fe10__fare_per_ticket_member_batch | knn           |                          0.809 |                        0.805 |                     -0.004 |                    0.742 |                  0.734 |               -0.008 |
| baseline__raw     | fe10__fare_per_ticket_member_batch | svc           |                          0.827 |                        0.822 |                     -0.005 |                    0.76  |                  0.752 |               -0.008 |
| baseline__raw     | fe10__fare_per_ticket_member_batch | decision_tree |                          0.803 |                        0.792 |                     -0.011 |                    0.702 |                  0.706 |                0.004 |
| baseline__raw     | fe10__fare_per_ticket_member_batch | random_forest |                          0.822 |                        0.809 |                     -0.013 |                    0.744 |                  0.732 |               -0.012 |
| baseline__raw     | fe10__fare_per_ticket_member_batch | extra_trees   |                          0.804 |                        0.799 |                     -0.005 |                    0.721 |                  0.717 |               -0.004 |
| baseline__raw     | fe10__fare_per_ticket_member_batch | xgb           |                          0.826 |                        0.811 |                     -0.015 |                    0.758 |                  0.738 |               -0.02  |

##### Summary

| compare_group                      |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:-----------------------------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| fe10__fare_per_ticket_member_batch |                     -0.00742857 |                         -0.015 |                          0.001 |               -0.00657143 |                    -0.02 |                    0.004 |

</details>

#### fe10__fare_per_ticket_member_fitted

<details>
<summary>Conclusion</summary>


##### Interpretation

- Verdict: model_specific_negative
- Recommended for specific models:

</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group                       | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:------------------------------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | fe10__fare_per_ticket_member_fitted | logreg        |                          0.786 |                        0.788 |                      0.002 |                    0.713 |                  0.716 |                0.003 |
| baseline__raw     | fe10__fare_per_ticket_member_fitted | knn           |                          0.809 |                        0.805 |                     -0.004 |                    0.742 |                  0.734 |               -0.008 |
| baseline__raw     | fe10__fare_per_ticket_member_fitted | svc           |                          0.827 |                        0.826 |                     -0.001 |                    0.76  |                  0.76  |                0     |
| baseline__raw     | fe10__fare_per_ticket_member_fitted | decision_tree |                          0.803 |                        0.796 |                     -0.007 |                    0.702 |                  0.707 |                0.005 |
| baseline__raw     | fe10__fare_per_ticket_member_fitted | random_forest |                          0.822 |                        0.818 |                     -0.004 |                    0.744 |                  0.741 |               -0.003 |
| baseline__raw     | fe10__fare_per_ticket_member_fitted | extra_trees   |                          0.804 |                        0.804 |                      0     |                    0.721 |                  0.722 |                0.001 |
| baseline__raw     | fe10__fare_per_ticket_member_fitted | xgb           |                          0.826 |                        0.82  |                     -0.006 |                    0.758 |                  0.749 |               -0.009 |

##### Summary

| compare_group                       |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:------------------------------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| fe10__fare_per_ticket_member_fitted |                     -0.00285714 |                         -0.007 |                          0.002 |               -0.00157143 |                   -0.009 |                    0.005 |

</details>

#### fe10__fare_per_ticket_member_full_context

<details>
<summary>Conclusion</summary>


##### Interpretation

- Verdict: model_specific_positive
- Recommended for specific models:
  - logreg: test_accuracy_mean: 0.003
  - knn: test_accuracy_mean: 0.011
    - Secondary gains:
      - test_f1_mean: 0.013
- Notable secondary improvements in non-recommended models:
  - decision_tree: test_f1_mean: 0.012

</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group                             | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:------------------------------------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | fe10__fare_per_ticket_member_full_context | logreg        |                          0.786 |                        0.789 |                      0.003 |                    0.713 |                  0.717 |                0.004 |
| baseline__raw     | fe10__fare_per_ticket_member_full_context | knn           |                          0.809 |                        0.82  |                      0.011 |                    0.742 |                  0.755 |                0.013 |
| baseline__raw     | fe10__fare_per_ticket_member_full_context | svc           |                          0.827 |                        0.827 |                      0     |                    0.76  |                  0.761 |                0.001 |
| baseline__raw     | fe10__fare_per_ticket_member_full_context | decision_tree |                          0.803 |                        0.802 |                     -0.001 |                    0.702 |                  0.714 |                0.012 |
| baseline__raw     | fe10__fare_per_ticket_member_full_context | random_forest |                          0.822 |                        0.823 |                      0.001 |                    0.744 |                  0.742 |               -0.002 |
| baseline__raw     | fe10__fare_per_ticket_member_full_context | extra_trees   |                          0.804 |                        0.805 |                      0.001 |                    0.721 |                  0.72  |               -0.001 |
| baseline__raw     | fe10__fare_per_ticket_member_full_context | xgb           |                          0.826 |                        0.827 |                      0.001 |                    0.758 |                  0.76  |                0.002 |

##### Summary

| compare_group                             |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:------------------------------------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| fe10__fare_per_ticket_member_full_context |                      0.00228571 |                         -0.001 |                          0.011 |                0.00414286 |                   -0.002 |                    0.013 |

</details>

</details>


#### Interpretation

Fare normalization is highly dependent on both the definition of passenger
grouping and the model consuming the resulting feature.

`Fare/FamilySize` is model-specific rather than generally beneficial. Logistic
Regression improves modestly, while Decision Tree receives the clearest
benefit (+0.004 accuracy, +0.009 F1). Several other models instead lose
performance.

Ticket-based normalization shows a stronger dependency on population context.
Batch-local normalization performs worst overall, while fitted counts reduce
much of its negative effect. Full prediction context reverses this pattern and
is the only tested normalization with positive mean changes in both accuracy
and F1.

KNN provides the clearest example. `Fare/TicketGroupSize` is detrimental under
both batch and fitted construction (-0.004 accuracy, -0.008 F1), but improves
by +0.011 accuracy and +0.013 F1 under full prediction context.

The separation between Ticket strategies is larger for normalized Fare than
for `TicketGroupSize` alone. An incomplete group count does not merely alter a
relational feature: when used as a denominator, it changes the scale of the
resulting Fare representation. Population semantics can therefore propagate
into downstream engineered features.

Family- and Ticket-normalized Fare also continue to produce different model
responses, supporting the earlier finding that family and ticket groups are
not interchangeable definitions of passenger grouping.

#### Interim conclusion

Replacing raw Fare with a normalized representation is not universally
beneficial. Family normalization provides useful model-specific information,
particularly for Decision Tree, while Ticket normalization depends strongly on
the completeness of the ticket-group representation.

Full-context `Fare/TicketGroupSize` is the strongest standalone Fare
normalization tested, producing a substantial improvement for KNN and no large
detriment for the remaining models.

---

#### Raw and normalized Fare

Normalization may preserve different information rather than provide a
complete replacement for raw `Fare`. Raw Fare was therefore retained alongside
each normalized representation to test whether the two forms are
complementary.


<details>
<summary>Comparison of raw + normalized Fare representations</summary>

| Model | Fare + Family ΔAcc | ΔF1 | Fare + Ticket Batch ΔAcc | ΔF1 | Fitted ΔAcc | ΔF1 | Full Context ΔAcc | ΔF1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | -0.001 | -0.002 | +0.002 | +0.002 | +0.002 | +0.002 | +0.003 | +0.005 |
| KNN | -0.007 | -0.008 | -0.005 | -0.009 | -0.007 | -0.007 | +0.004 | +0.010 |
| SVC | -0.004 | -0.006 | -0.012 | -0.017 | -0.005 | -0.006 | -0.002 | -0.002 |
| Decision Tree | +0.008 | +0.028 | -0.012 | +0.004 | -0.006 | +0.009 | +0.008 | +0.032 |
| Random Forest | -0.005 | -0.008 | -0.013 | -0.013 | -0.005 | -0.004 | -0.002 | -0.003 |
| Extra Trees | +0.001 | -0.002 | -0.005 | -0.008 | +0.002 | 0.000 | +0.002 | +0.001 |
| XGBoost | -0.009 | -0.009 | -0.007 | -0.005 | -0.002 | -0.001 | +0.008 | +0.014 |

</details>

<details>
<summary>Individual experiment results</summary>

#### cb04__fare_and_fare_per_family

_Description pending._

<details>
<summary>Conclusion</summary>


##### Interpretation

- Verdict: mixed
- Recommended for specific models:
  - decision_tree: test_accuracy_mean: 0.008
    - Secondary gains:
      - test_f1_mean: 0.028


##### Conclusion

_Conclusion pending._

</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group                  | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:-------------------------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | cb04__fare_and_fare_per_family | logreg        |                          0.786 |                        0.785 |                     -0.001 |                    0.713 |                  0.711 |               -0.002 |
| baseline__raw     | cb04__fare_and_fare_per_family | knn           |                          0.809 |                        0.802 |                     -0.007 |                    0.742 |                  0.734 |               -0.008 |
| baseline__raw     | cb04__fare_and_fare_per_family | svc           |                          0.827 |                        0.823 |                     -0.004 |                    0.76  |                  0.754 |               -0.006 |
| baseline__raw     | cb04__fare_and_fare_per_family | decision_tree |                          0.803 |                        0.811 |                      0.008 |                    0.702 |                  0.73  |                0.028 |
| baseline__raw     | cb04__fare_and_fare_per_family | random_forest |                          0.822 |                        0.817 |                     -0.005 |                    0.744 |                  0.736 |               -0.008 |
| baseline__raw     | cb04__fare_and_fare_per_family | extra_trees   |                          0.804 |                        0.805 |                      0.001 |                    0.721 |                  0.719 |               -0.002 |
| baseline__raw     | cb04__fare_and_fare_per_family | xgb           |                          0.826 |                        0.817 |                     -0.009 |                    0.758 |                  0.749 |               -0.009 |

##### Summary

| compare_group                  |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:-------------------------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| cb04__fare_and_fare_per_family |                     -0.00242857 |                         -0.009 |                          0.008 |                    -0.001 |                   -0.009 |                    0.028 |

</details>

#### cb05__fare_and_fare_per_ticket_batch


<details>
<summary>Conclusion</summary>


##### Interpretation

- Verdict: model_specific_negative
- Recommended for specific models:

</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group                        | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:-------------------------------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | cb05__fare_and_fare_per_ticket_batch | logreg        |                          0.786 |                        0.788 |                      0.002 |                    0.713 |                  0.715 |                0.002 |
| baseline__raw     | cb05__fare_and_fare_per_ticket_batch | knn           |                          0.809 |                        0.804 |                     -0.005 |                    0.742 |                  0.733 |               -0.009 |
| baseline__raw     | cb05__fare_and_fare_per_ticket_batch | svc           |                          0.827 |                        0.815 |                     -0.012 |                    0.76  |                  0.743 |               -0.017 |
| baseline__raw     | cb05__fare_and_fare_per_ticket_batch | decision_tree |                          0.803 |                        0.791 |                     -0.012 |                    0.702 |                  0.706 |                0.004 |
| baseline__raw     | cb05__fare_and_fare_per_ticket_batch | random_forest |                          0.822 |                        0.809 |                     -0.013 |                    0.744 |                  0.731 |               -0.013 |
| baseline__raw     | cb05__fare_and_fare_per_ticket_batch | extra_trees   |                          0.804 |                        0.799 |                     -0.005 |                    0.721 |                  0.713 |               -0.008 |
| baseline__raw     | cb05__fare_and_fare_per_ticket_batch | xgb           |                          0.826 |                        0.819 |                     -0.007 |                    0.758 |                  0.753 |               -0.005 |

##### Summary

| compare_group                        |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:-------------------------------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| cb05__fare_and_fare_per_ticket_batch |                     -0.00742857 |                         -0.013 |                          0.002 |               -0.00657143 |                   -0.017 |                    0.004 |

</details>

#### cb05__fare_and_fare_per_ticket_fitted

<details>
<summary>Conclusion</summary>


##### Interpretation

- Verdict: model_specific_negative
- Recommended for specific models:

</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group                         | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:--------------------------------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | cb05__fare_and_fare_per_ticket_fitted | logreg        |                          0.786 |                        0.788 |                      0.002 |                    0.713 |                  0.715 |                0.002 |
| baseline__raw     | cb05__fare_and_fare_per_ticket_fitted | knn           |                          0.809 |                        0.802 |                     -0.007 |                    0.742 |                  0.735 |               -0.007 |
| baseline__raw     | cb05__fare_and_fare_per_ticket_fitted | svc           |                          0.827 |                        0.822 |                     -0.005 |                    0.76  |                  0.754 |               -0.006 |
| baseline__raw     | cb05__fare_and_fare_per_ticket_fitted | decision_tree |                          0.803 |                        0.797 |                     -0.006 |                    0.702 |                  0.711 |                0.009 |
| baseline__raw     | cb05__fare_and_fare_per_ticket_fitted | random_forest |                          0.822 |                        0.817 |                     -0.005 |                    0.744 |                  0.74  |               -0.004 |
| baseline__raw     | cb05__fare_and_fare_per_ticket_fitted | extra_trees   |                          0.804 |                        0.806 |                      0.002 |                    0.721 |                  0.721 |                0     |
| baseline__raw     | cb05__fare_and_fare_per_ticket_fitted | xgb           |                          0.826 |                        0.824 |                     -0.002 |                    0.758 |                  0.757 |               -0.001 |

##### Summary

| compare_group                         |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:--------------------------------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| cb05__fare_and_fare_per_ticket_fitted |                          -0.003 |                         -0.007 |                          0.002 |                    -0.001 |                   -0.007 |                    0.009 |

</details>

#### cb05__fare_and_fare_per_ticket_full_context

<details>
<summary>Conclusion</summary>


##### Interpretation

- Verdict: model_specific_positive
- Recommended for specific models:
  - logreg: test_accuracy_mean: 0.003
  - knn: test_accuracy_mean: 0.004
    - Secondary gains:
      - test_f1_mean: 0.01
  - decision_tree: test_accuracy_mean: 0.008
    - Secondary gains:
      - test_f1_mean: 0.032
  - xgb: test_accuracy_mean: 0.008
    - Secondary gains:
      - test_f1_mean: 0.014

</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group                               | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:--------------------------------------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | cb05__fare_and_fare_per_ticket_full_context | logreg        |                          0.786 |                        0.789 |                      0.003 |                    0.713 |                  0.718 |                0.005 |
| baseline__raw     | cb05__fare_and_fare_per_ticket_full_context | knn           |                          0.809 |                        0.813 |                      0.004 |                    0.742 |                  0.752 |                0.01  |
| baseline__raw     | cb05__fare_and_fare_per_ticket_full_context | svc           |                          0.827 |                        0.825 |                     -0.002 |                    0.76  |                  0.758 |               -0.002 |
| baseline__raw     | cb05__fare_and_fare_per_ticket_full_context | decision_tree |                          0.803 |                        0.811 |                      0.008 |                    0.702 |                  0.734 |                0.032 |
| baseline__raw     | cb05__fare_and_fare_per_ticket_full_context | random_forest |                          0.822 |                        0.82  |                     -0.002 |                    0.744 |                  0.741 |               -0.003 |
| baseline__raw     | cb05__fare_and_fare_per_ticket_full_context | extra_trees   |                          0.804 |                        0.806 |                      0.002 |                    0.721 |                  0.722 |                0.001 |
| baseline__raw     | cb05__fare_and_fare_per_ticket_full_context | xgb           |                          0.826 |                        0.834 |                      0.008 |                    0.758 |                  0.772 |                0.014 |

##### Summary

| compare_group                               |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:--------------------------------------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| cb05__fare_and_fare_per_ticket_full_context |                           0.003 |                         -0.002 |                          0.008 |                0.00814286 |                   -0.003 |                    0.032 |

</details>

</details>


#### Interpretation

Retaining raw `Fare` does not generally rescue weak normalized Fare
representations. Batch-local and fitted `Fare/TicketGroupSize` remain negative
overall, suggesting that their earlier weakness cannot primarily be explained
by information lost when raw Fare was replaced.

Full-context Ticket normalization behaves differently. Decision Tree improves
from -0.001 accuracy / +0.012 F1 with normalized Fare alone to +0.008 / +0.032
when raw Fare is retained. XGBoost similarly changes from +0.001 / +0.002 to
+0.008 / +0.014.

KNN shows the opposite interaction. Full-context normalized Fare alone produces
+0.011 accuracy / +0.013 F1, while adding raw Fare reduces the gain to
+0.004 / +0.010. The normalized representation therefore appears more useful
as a replacement for raw Fare for KNN.

Decision Tree also benefits strongly from `Fare + Fare/FamilySize`
(+0.008 accuracy, +0.028 F1), suggesting that raw and meaningful normalized
Fare representations can provide complementary information to this model.

#### Interim conclusion

Raw and normalized Fare are complementary only for specific combinations of
model and group definition. Restoring raw Fare does not repair the poor
behavior of batch-local or fitted Ticket normalization, while Decision Tree
and XGBoost show substantial complementarity with specific normalized
representations.

---

#### Multiple Fare representations

Because FamilySize and TicketGroupSize appear to represent different passenger
relationships, both normalized Fare representations were supplied together to
test whether their information could be complementary.

Two configurations were examined:

- `Fare + Fare/FamilySize + Fare/TicketGroupSize`
- `Fare/FamilySize + Fare/TicketGroupSize`, excluding raw Fare

The second configuration was introduced as a follow-up after the first
produced an unexpected Decision Tree interaction.

<details>
<summary>Comparison of all Fare representations</summary>

| Model | All Fare Batch ΔAcc | ΔF1 | Fitted ΔAcc | ΔF1 | Full Context ΔAcc | ΔF1 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | -0.001 | -0.003 | -0.003 | -0.004 | +0.001 | +0.002 |
| KNN | -0.008 | -0.008 | -0.004 | -0.002 | +0.002 | +0.007 |
| SVC | -0.010 | -0.013 | -0.011 | -0.014 | -0.009 | -0.012 |
| Decision Tree | +0.011 | +0.039 | +0.011 | +0.040 | +0.005 | +0.028 |
| Random Forest | -0.007 | -0.007 | +0.001 | +0.003 | -0.012 | -0.015 |
| Extra Trees | -0.004 | -0.004 | +0.002 | +0.002 | -0.004 | -0.005 |
| XGBoost | -0.004 | -0.004 | -0.001 | 0.000 | -0.007 | -0.008 |

</details>

<details>
<summary>Comparison of raw + normalized Fare representations</summary>

#### cb06__all_fare_features_batch

<details>
<summary>Conclusion</summary>


##### Interpretation

- Verdict: mixed
- Recommended for specific models:
  - decision_tree: test_accuracy_mean: 0.011
    - Secondary gains:
      - test_f1_mean: 0.039

</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group                 | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:------------------------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | cb06__all_fare_features_batch | logreg        |                          0.786 |                        0.785 |                     -0.001 |                    0.713 |                  0.71  |               -0.003 |
| baseline__raw     | cb06__all_fare_features_batch | knn           |                          0.809 |                        0.801 |                     -0.008 |                    0.742 |                  0.734 |               -0.008 |
| baseline__raw     | cb06__all_fare_features_batch | svc           |                          0.827 |                        0.817 |                     -0.01  |                    0.76  |                  0.747 |               -0.013 |
| baseline__raw     | cb06__all_fare_features_batch | decision_tree |                          0.803 |                        0.814 |                      0.011 |                    0.702 |                  0.741 |                0.039 |
| baseline__raw     | cb06__all_fare_features_batch | random_forest |                          0.822 |                        0.815 |                     -0.007 |                    0.744 |                  0.737 |               -0.007 |
| baseline__raw     | cb06__all_fare_features_batch | extra_trees   |                          0.804 |                        0.8   |                     -0.004 |                    0.721 |                  0.717 |               -0.004 |
| baseline__raw     | cb06__all_fare_features_batch | xgb           |                          0.826 |                        0.822 |                     -0.004 |                    0.758 |                  0.754 |               -0.004 |

##### Summary

| compare_group                 |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:------------------------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| cb06__all_fare_features_batch |                     -0.00328571 |                          -0.01 |                          0.011 |                         0 |                   -0.013 |                    0.039 |

</details>

#### cb06__all_fare_features_fitted

<details>
<summary>Conclusion</summary>


##### Interpretation

- Verdict: mixed
- Recommended for specific models:
  - decision_tree: test_accuracy_mean: 0.011
    - Secondary gains:
      - test_f1_mean: 0.04

</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group                  | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:-------------------------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | cb06__all_fare_features_fitted | logreg        |                          0.786 |                        0.783 |                     -0.003 |                    0.713 |                  0.709 |               -0.004 |
| baseline__raw     | cb06__all_fare_features_fitted | knn           |                          0.809 |                        0.805 |                     -0.004 |                    0.742 |                  0.74  |               -0.002 |
| baseline__raw     | cb06__all_fare_features_fitted | svc           |                          0.827 |                        0.816 |                     -0.011 |                    0.76  |                  0.746 |               -0.014 |
| baseline__raw     | cb06__all_fare_features_fitted | decision_tree |                          0.803 |                        0.814 |                      0.011 |                    0.702 |                  0.742 |                0.04  |
| baseline__raw     | cb06__all_fare_features_fitted | random_forest |                          0.822 |                        0.823 |                      0.001 |                    0.744 |                  0.747 |                0.003 |
| baseline__raw     | cb06__all_fare_features_fitted | extra_trees   |                          0.804 |                        0.806 |                      0.002 |                    0.721 |                  0.723 |                0.002 |
| baseline__raw     | cb06__all_fare_features_fitted | xgb           |                          0.826 |                        0.825 |                     -0.001 |                    0.758 |                  0.758 |                0     |

##### Summary

| compare_group                  |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:-------------------------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| cb06__all_fare_features_fitted |                    -0.000714286 |                         -0.011 |                          0.011 |                0.00357143 |                   -0.014 |                     0.04 |

</details>

#### cb06__all_fare_features_full_context

<details>
<summary>Conclusion</summary>


##### Interpretation

- Verdict: mixed
- Recommended for specific models:
  - decision_tree: test_accuracy_mean: 0.005
    - Secondary gains:
      - test_f1_mean: 0.028

</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group                        | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:-------------------------------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | cb06__all_fare_features_full_context | logreg        |                          0.786 |                        0.787 |                      0.001 |                    0.713 |                  0.715 |                0.002 |
| baseline__raw     | cb06__all_fare_features_full_context | knn           |                          0.809 |                        0.811 |                      0.002 |                    0.742 |                  0.749 |                0.007 |
| baseline__raw     | cb06__all_fare_features_full_context | svc           |                          0.827 |                        0.818 |                     -0.009 |                    0.76  |                  0.748 |               -0.012 |
| baseline__raw     | cb06__all_fare_features_full_context | decision_tree |                          0.803 |                        0.808 |                      0.005 |                    0.702 |                  0.73  |                0.028 |
| baseline__raw     | cb06__all_fare_features_full_context | random_forest |                          0.822 |                        0.81  |                     -0.012 |                    0.744 |                  0.729 |               -0.015 |
| baseline__raw     | cb06__all_fare_features_full_context | extra_trees   |                          0.804 |                        0.8   |                     -0.004 |                    0.721 |                  0.716 |               -0.005 |
| baseline__raw     | cb06__all_fare_features_full_context | xgb           |                          0.826 |                        0.819 |                     -0.007 |                    0.758 |                  0.75  |               -0.008 |

##### Summary

| compare_group                        |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:-------------------------------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| cb06__all_fare_features_full_context |                     -0.00342857 |                         -0.012 |                          0.005 |              -0.000428571 |                   -0.015 |                    0.028 |

</details>

</details>

Batch and fitted Ticket representations produce an unexpected result for
Decision Tree. Despite performing poorly in simpler Fare configurations, both
produce the strongest Decision Tree result once raw Fare and Family-normalized
Fare are simultaneously available:

- batch: +0.011 accuracy / +0.039 F1
- fitted: +0.011 accuracy / +0.040 F1
- full context: +0.005 accuracy / +0.028 F1

The fitted result reproducing the batch result makes it less likely that the
batch result is merely an isolated configuration anomaly. It instead suggests
that Decision Tree is exploiting an interaction between the available Fare
representations.

Importantly, the full-context representation no longer performs best. A
representation that is more useful in isolation is therefore not necessarily
the representation that contributes the most additional information when
other related features are already available.

#### Follow-up: removing raw Fare

To determine whether the Decision Tree improvement came from combining the two
normalized representations or depended on raw Fare, both normalized Fare
features were tested without raw `Fare`.

<details>
<summary>Normalized Fare combinations without raw Fare</summary>

| Model | Batch ΔAcc | ΔF1 | Fitted ΔAcc | ΔF1 | Full Context ΔAcc | ΔF1 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | +0.002 | +0.003 | +0.002 | +0.003 | 0.000 | +0.001 |
| KNN | -0.003 | -0.002 | -0.002 | +0.001 | +0.001 | +0.005 |
| SVC | -0.007 | -0.008 | -0.007 | -0.008 | -0.003 | -0.004 |
| Decision Tree | +0.003 | +0.012 | +0.003 | +0.013 | +0.001 | +0.004 |
| Random Forest | -0.014 | -0.019 | -0.005 | -0.008 | -0.003 | -0.006 |
| Extra Trees | -0.002 | -0.003 | +0.003 | +0.003 | +0.004 | 0.000 |
| XGBoost | -0.011 | -0.014 | -0.004 | -0.005 | -0.003 | -0.003 |

</details>

<details>
<summary>Comparison of raw + normalized Fare representations</summary>

#### cb09__fare_per_family_and_ticket_batch

<details>
<summary>Conclusion</summary>


##### Interpretation

- Verdict: mixed
- Recommended for specific models:
  - decision_tree: test_accuracy_mean: 0.003
    - Secondary gains:
      - test_f1_mean: 0.012


</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group                          | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:---------------------------------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | cb09__fare_per_family_and_ticket_batch | logreg        |                          0.786 |                        0.788 |                      0.002 |                    0.713 |                  0.716 |                0.003 |
| baseline__raw     | cb09__fare_per_family_and_ticket_batch | knn           |                          0.809 |                        0.806 |                     -0.003 |                    0.742 |                  0.74  |               -0.002 |
| baseline__raw     | cb09__fare_per_family_and_ticket_batch | svc           |                          0.827 |                        0.82  |                     -0.007 |                    0.76  |                  0.752 |               -0.008 |
| baseline__raw     | cb09__fare_per_family_and_ticket_batch | decision_tree |                          0.803 |                        0.806 |                      0.003 |                    0.702 |                  0.714 |                0.012 |
| baseline__raw     | cb09__fare_per_family_and_ticket_batch | random_forest |                          0.822 |                        0.808 |                     -0.014 |                    0.744 |                  0.725 |               -0.019 |
| baseline__raw     | cb09__fare_per_family_and_ticket_batch | extra_trees   |                          0.804 |                        0.802 |                     -0.002 |                    0.721 |                  0.718 |               -0.003 |
| baseline__raw     | cb09__fare_per_family_and_ticket_batch | xgb           |                          0.826 |                        0.815 |                     -0.011 |                    0.758 |                  0.744 |               -0.014 |

##### Summary

| compare_group                          |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:---------------------------------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| cb09__fare_per_family_and_ticket_batch |                     -0.00457143 |                         -0.014 |                          0.003 |               -0.00442857 |                   -0.019 |                    0.012 |

</details>

#### cb09__fare_per_family_and_ticket_fitted

<details>
<summary>Conclusion</summary>


##### Interpretation

- Verdict: mixed
- Recommended for specific models:
  - decision_tree: test_accuracy_mean: 0.003
    - Secondary gains:
      - test_f1_mean: 0.013
  - extra_trees: test_accuracy_mean: 0.003

</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group                           | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:----------------------------------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | cb09__fare_per_family_and_ticket_fitted | logreg        |                          0.786 |                        0.788 |                      0.002 |                    0.713 |                  0.716 |                0.003 |
| baseline__raw     | cb09__fare_per_family_and_ticket_fitted | knn           |                          0.809 |                        0.807 |                     -0.002 |                    0.742 |                  0.743 |                0.001 |
| baseline__raw     | cb09__fare_per_family_and_ticket_fitted | svc           |                          0.827 |                        0.82  |                     -0.007 |                    0.76  |                  0.752 |               -0.008 |
| baseline__raw     | cb09__fare_per_family_and_ticket_fitted | decision_tree |                          0.803 |                        0.806 |                      0.003 |                    0.702 |                  0.715 |                0.013 |
| baseline__raw     | cb09__fare_per_family_and_ticket_fitted | random_forest |                          0.822 |                        0.817 |                     -0.005 |                    0.744 |                  0.736 |               -0.008 |
| baseline__raw     | cb09__fare_per_family_and_ticket_fitted | extra_trees   |                          0.804 |                        0.807 |                      0.003 |                    0.721 |                  0.724 |                0.003 |
| baseline__raw     | cb09__fare_per_family_and_ticket_fitted | xgb           |                          0.826 |                        0.822 |                     -0.004 |                    0.758 |                  0.753 |               -0.005 |

##### Summary

| compare_group                           |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:----------------------------------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| cb09__fare_per_family_and_ticket_fitted |                     -0.00142857 |                         -0.007 |                          0.003 |              -0.000142857 |                   -0.008 |                    0.013 |

</details>

#### cb09__fare_per_family_and_ticket_full_context

<details>
<summary>Conclusion</summary>


##### Interpretation

- Verdict: mixed
- Recommended for specific models:
  - extra_trees: test_accuracy_mean: 0.004

</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group                                 | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:----------------------------------------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | cb09__fare_per_family_and_ticket_full_context | logreg        |                          0.786 |                        0.786 |                      0     |                    0.713 |                  0.714 |                0.001 |
| baseline__raw     | cb09__fare_per_family_and_ticket_full_context | knn           |                          0.809 |                        0.81  |                      0.001 |                    0.742 |                  0.747 |                0.005 |
| baseline__raw     | cb09__fare_per_family_and_ticket_full_context | svc           |                          0.827 |                        0.824 |                     -0.003 |                    0.76  |                  0.756 |               -0.004 |
| baseline__raw     | cb09__fare_per_family_and_ticket_full_context | decision_tree |                          0.803 |                        0.804 |                      0.001 |                    0.702 |                  0.706 |                0.004 |
| baseline__raw     | cb09__fare_per_family_and_ticket_full_context | random_forest |                          0.822 |                        0.819 |                     -0.003 |                    0.744 |                  0.738 |               -0.006 |
| baseline__raw     | cb09__fare_per_family_and_ticket_full_context | extra_trees   |                          0.804 |                        0.808 |                      0.004 |                    0.721 |                  0.721 |                0     |
| baseline__raw     | cb09__fare_per_family_and_ticket_full_context | xgb           |                          0.826 |                        0.823 |                     -0.003 |                    0.758 |                  0.755 |               -0.003 |

##### Summary

| compare_group                                 |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:----------------------------------------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| cb09__fare_per_family_and_ticket_full_context |                    -0.000428571 |                         -0.003 |                          0.004 |              -0.000428571 |                   -0.006 |                    0.005 |

</details>

</details>

Removing raw Fare substantially reduces the Decision Tree gains. The two
normalized representations alone therefore do not reproduce the effect seen
when all three representations are available.

For Decision Tree, `Fare + Fare/FamilySize` appears to form an important base
combination. Adding batch or fitted Ticket-normalized Fare provides a further
+0.003 accuracy and approximately +0.011–0.012 F1 relative to that
configuration, while adding the full-context representation provides no F1
improvement and reduces accuracy by 0.003.

This suggests that the value of a Fare representation is conditional on the
other representations available to the model. A feature that performs poorly
alone may still provide complementary partitioning information when combined
with related features.

#### Similarity diagnostic

A preliminary feature-similarity diagnostic supports the hypothesis that
full-context Ticket normalization overlaps more strongly with Family
normalization.

| Ticket strategy | Group-size equality | Group-size MAE | Fare Pearson | Fare Spearman | Exact Fare equality |
|---|---:|---:|---:|---:|---:|
| Batch | 0.587 | 0.922 | 0.777 | 0.586 | 0.587 |
| Fitted | 0.542 | 0.844 | 0.845 | 0.672 | 0.542 |
| Full context | 0.827 | 0.307 | 0.840 | 0.866 | 0.827 |

Under full prediction context, `FamilySize` and `TicketGroupSize` are exactly
equal for approximately 82.7% of validation passengers, compared with 58.7%
under batch-local construction and 54.2% under fitted construction. The mean
absolute difference between the group-size representations also falls to
0.307 under full context.

Because both normalized features use the same Fare numerator, this results in
`Fare/FamilySize` and `Fare/TicketGroupSize` being exactly equal for the same
82.7% of passengers under full context. Their rank similarity also increases
substantially, with Spearman correlation rising from 0.586 for batch and 0.672
for fitted to 0.866 under full context.

Pearson correlation does not increase monotonically: fitted (0.845) is
slightly higher than full context (0.840). The evidence therefore does not
support a general claim that full-context normalization is more correlated
under every measure. Instead, it supports a more specific form of structural
overlap: full-context Ticket normalization produces substantially more exact
agreement with Family normalization and a more similar ordering of passenger
Fare values.

This provides a plausible explanation for the Decision Tree interaction seen
in CB06. Once `Fare/FamilySize` is available, full-context
`Fare/TicketGroupSize` may provide fewer distinct candidate partitions than
the batch or fitted representations. The latter are less complete estimates
of the passenger's full ticket group, but may consequently provide more
complementary threshold structure to the constrained tree.

This diagnostic supports the redundancy/complementarity hypothesis but does
not establish that it caused the observed performance difference. Confirming
the mechanism would require examining feature usage and split behavior across
the fitted trees.

#### Findings

- Fare normalization is strongly dependent on both the definition of passenger
  grouping and the model using the resulting representation. Neither
  `Fare/FamilySize` nor `Fare/TicketGroupSize` is a generally superior
  replacement for raw `Fare`.

- The population semantics of `TicketGroupSize` become more consequential when
  the feature is used as the denominator of another feature. Batch-local
  `Fare/TicketGroupSize` was broadly detrimental, fitted normalization reduced
  much of this negative effect, and full-context normalization was the only
  Ticket-normalized Fare representation with positive mean changes in both
  accuracy and F1 when used as a replacement for raw Fare.

- KNN showed the clearest standalone benefit from full-context Ticket
  normalization. Replacing raw Fare with full-context `Fare/TicketGroupSize`
  improved accuracy by +0.011 and F1 by +0.013, while the batch and fitted
  versions were detrimental. This indicates that the usefulness of a derived
  feature can depend not only on its formula, but also on the population used
  to construct one of its inputs.

- Restoring raw `Fare` did not generally rescue the weak batch or fitted
  Ticket-normalized representations. Their poor standalone behavior therefore
  cannot be explained simply by information lost when raw Fare was replaced.

- Raw and normalized Fare can nevertheless be complementary for specific
  models. Decision Tree benefited from `Fare + Fare/FamilySize`
  (+0.008 accuracy, +0.028 F1), while full-context
  `Fare/TicketGroupSize` became substantially more useful to Decision Tree and
  XGBoost when raw Fare was retained.

- Combining all three Fare representations exposed a different interaction for
  Decision Tree. `Fare + Fare/FamilySize + Fare/TicketGroupSize` produced
  +0.011 accuracy / +0.039 F1 with batch Ticket counts and
  +0.011 / +0.040 with fitted counts, compared with +0.005 / +0.028 under
  full prediction context.

- CB09 showed that this Decision Tree effect does not come simply from combining
  the two normalized Fare representations. Removing raw Fare reduced the
  corresponding gains to +0.003 / +0.012 for batch, +0.003 / +0.013 for
  fitted, and +0.001 / +0.004 for full context. Raw Fare is therefore an
  important part of the interaction observed in CB06.

- The feature-similarity diagnostic found substantial structural overlap between
  Family and full-context Ticket representations. `FamilySize` and
  full-context `TicketGroupSize` were exactly equal for 82.7% of validation
  passengers, compared with 58.7% for batch and 54.2% for fitted Ticket counts.
  Their mean absolute group-size difference also fell from 0.922 (batch) and
  0.844 (fitted) to 0.307 under full context.

- Because both normalized Fare features share the same Fare numerator, this
  denominator agreement resulted in `Fare/FamilySize` and
  `Fare/TicketGroupSize` being exactly equal for the same 82.7% of passengers
  under full context. Their Spearman correlation also increased substantially:
  0.586 for batch, 0.672 for fitted, and 0.866 for full context.

- The similarity increase is not universal across every measure. Pearson
  correlation was 0.777 for batch, 0.845 for fitted, and 0.840 for full
  context. The diagnostic therefore supports increased exact and rank-based
  overlap under full context rather than a general claim that full-context
  normalization is more correlated according to every similarity measure.

- FamilySize and TicketGroupSize are therefore neither interchangeable nor
  completely independent representations. With incomplete Ticket information
  they frequently describe different group structures, while complete Ticket
  context causes the two representations to coincide for a large majority of
  passengers.

- More complete feature semantics do not necessarily imply greater marginal
  predictive value. Full-context Ticket normalization was generally the
  strongest standalone Ticket-based Fare representation, yet it contributed
  less than batch or fitted normalization to Decision Tree once raw Fare and
  Family-normalized Fare were already available.

#### Hypotheses

- The poor behavior of batch-local `Fare/TicketGroupSize` when used alone is
  likely related to instability in its denominator. A passenger's normalized
  Fare can change according to which same-ticket passengers happen to be
  present in the prediction batch, altering both the scale and meaning of the
  feature.

- Full prediction context produces a more complete estimate of the passenger's
  ticket group and therefore a more stable per-ticket Fare representation.
  This may explain why full-context normalization performs substantially better
  than batch or fitted normalization when the Ticket-normalized feature is used
  alone, particularly for KNN.

- KNN may benefit from full-context Fare normalization because replacing raw
  Fare with a group-relative value changes the geometry of the feature space.
  The improvement disappearing or shrinking when raw Fare is restored is
  consistent with this possibility, but the current experiments do not
  directly establish the mechanism.

- Decision Tree appears to benefit from having access to both absolute and
  relative Fare information. Raw `Fare` preserves absolute price, while
  `Fare/FamilySize` and `Fare/TicketGroupSize` provide alternative
  group-relative representations. The strong reduction observed in CB09
  suggests that raw Fare acts as an important component of this combination
  rather than the two normalized representations being sufficient by
  themselves.

- The similarity diagnostic provides a plausible explanation for why batch and
  fitted Ticket normalization add more value than full-context normalization in
  the three-representation Decision Tree configuration. Under full context,
  `Fare/TicketGroupSize` is identical to `Fare/FamilySize` for 82.7% of
  validation passengers and has substantially greater rank similarity.
  Consequently, it may offer the constrained tree fewer distinct useful
  thresholds once `Fare/FamilySize` is already available.

- Batch and fitted Ticket normalization are less complete representations of
  the passenger's full ticket group, but their greater difference from
  `Fare/FamilySize` may create additional candidate partitions for the
  Decision Tree. In this specific feature combination, this additional
  complementarity may be more useful than the greater semantic completeness of
  the full-context representation.

- This explanation is supported by the measured feature overlap and the
  controlled CB09 comparison, but it is not a demonstrated causal mechanism.
  Confirming it would require examining feature usage, thresholds, and
  fold-level tree structures. Such analysis is not currently necessary for
  feature selection unless this interaction becomes important to the final
  model configuration.

- More broadly, these experiments suggest that feature quality should not be
  treated as an intrinsic property of a representation. Its usefulness depends
  on the model's inductive structure, the other representations already
  available, and—in the case of population-dependent features—the information
  context available at prediction time.

#### Current recommendation

Fare representation should remain model-specific rather than adopting a single
engineered form across all models.

- **Logistic Regression:** retain raw Fare as the default. Normalized
  representations produced only small improvements that do not currently
  justify additional complexity or context requirements.

- **KNN:** carry full-context `Fare/TicketGroupSize` forward as a
  context-dependent candidate, preferably replacing rather than supplementing
  raw Fare. If full prediction context is unavailable, retain raw Fare.

- **SVC:** retain raw Fare. Fare normalization and representation stacking did
  not provide a compelling improvement.

- **Decision Tree:** carry
  `Fare + Fare/FamilySize + fitted Fare/TicketGroupSize` forward as the primary
  candidate. It produced the strongest Fare-domain result
  (+0.011 accuracy, +0.040 F1) while retaining inductive prediction semantics.
  `Fare + Fare/FamilySize` remains a useful simpler alternative if the extra
  representation does not survive final feature combination.

- **Random Forest:** retain raw Fare for now. Engineered Fare representations
  provided little consistent benefit. Whether Fare itself should ultimately be
  retained remains dependent on the final Age configuration.

- **Extra Trees:** retain raw Fare for now. Small gains from some normalized
  combinations are not yet compelling enough to justify their added complexity
  or context assumptions.

- **XGBoost:** carry
  `Fare + full-context Fare/TicketGroupSize` forward as a context-dependent
  candidate (+0.008 accuracy, +0.014 F1). Retain raw Fare when full prediction
  context is unavailable.

These are candidates for final feature-combination testing rather than final
model configurations. In particular, full-context representations should only
be retained when the intended prediction setting makes the required population
context available.

---

### Feature Combination

Two individually informative features can sometimes be combined into a new
categorical representation, allowing their joint values to be treated as a
single feature.

This investigation was designed as a small proof of concept: if two important
features are available, can combining them into a single representation improve
model performance, even when there is no specific domain reason requiring the
combination?

`Sex` and `Pclass` were selected because they showed the strongest relationships
with the target among the raw features. This made them useful candidates for
producing a clear result rather than choosing weaker features whose effect might
be too small to interpret.

Two representations were tested:

- **FE12:** replace `Sex` and `Pclass` with `Sex_Pclass`.
- **CB08:** retain `Sex` and `Pclass` and add `Sex_Pclass`.

CB08 was originally introduced as a follow-up after the earlier FE12 results
suggested that replacing the source features caused substantial F1 losses. It
tests whether the combined representation becomes more useful when the models
retain access to its original components.

#### Experiments:

#### fe12__sex_pclass

<details>
<summary>Interpretation</summary>

- Verdict: mixed
- Recommended for specific models:
  - logreg: test_accuracy_mean: 0.016
  - extra_trees: test_accuracy_mean: 0.006
    - Secondary losses:
      - test_f1_mean: -0.019

</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group    | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:-----------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | fe12__sex_pclass | logreg        |                          0.786 |                        0.802 |                      0.016 |                    0.713 |                  0.713 |                0     |
| baseline__raw     | fe12__sex_pclass | knn           |                          0.809 |                        0.806 |                     -0.003 |                    0.742 |                  0.735 |               -0.007 |
| baseline__raw     | fe12__sex_pclass | svc           |                          0.827 |                        0.828 |                      0.001 |                    0.76  |                  0.747 |               -0.013 |
| baseline__raw     | fe12__sex_pclass | decision_tree |                          0.803 |                        0.798 |                     -0.005 |                    0.702 |                  0.692 |               -0.01  |
| baseline__raw     | fe12__sex_pclass | random_forest |                          0.822 |                        0.814 |                     -0.008 |                    0.744 |                  0.71  |               -0.034 |
| baseline__raw     | fe12__sex_pclass | extra_trees   |                          0.804 |                        0.81  |                      0.006 |                    0.721 |                  0.702 |               -0.019 |
| baseline__raw     | fe12__sex_pclass | xgb           |                          0.826 |                        0.825 |                     -0.001 |                    0.758 |                  0.751 |               -0.007 |

##### Summary

| compare_group    |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:-----------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| fe12__sex_pclass |                     0.000857143 |                         -0.008 |                          0.016 |                -0.0128571 |                   -0.034 |                        0 |

</details>

#### cb08__sex_pclass_features

<details>
<summary>Interpretation</summary>

- Verdict: mixed
- Recommended for specific models:
  - logreg: test_accuracy_mean: 0.016
  - extra_trees: test_accuracy_mean: 0.003
    - Secondary losses:
      - test_f1_mean: -0.021


</details>

<details>
<summary>Experiment details</summary>

##### Comparison vs baseline__raw

| reference_group   | compare_group             | model_name    |   test_accuracy_mean_reference |   test_accuracy_mean_compare |   test_accuracy_mean_delta |   test_f1_mean_reference |   test_f1_mean_compare |   test_f1_mean_delta |
|:------------------|:--------------------------|:--------------|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-----------------------:|---------------------:|
| baseline__raw     | cb08__sex_pclass_features | logreg        |                          0.786 |                        0.802 |                      0.016 |                    0.713 |                  0.713 |                0     |
| baseline__raw     | cb08__sex_pclass_features | knn           |                          0.809 |                        0.809 |                      0     |                    0.742 |                  0.738 |               -0.004 |
| baseline__raw     | cb08__sex_pclass_features | svc           |                          0.827 |                        0.827 |                      0     |                    0.76  |                  0.75  |               -0.01  |
| baseline__raw     | cb08__sex_pclass_features | decision_tree |                          0.803 |                        0.803 |                      0     |                    0.702 |                  0.702 |                0     |
| baseline__raw     | cb08__sex_pclass_features | random_forest |                          0.822 |                        0.815 |                     -0.007 |                    0.744 |                  0.729 |               -0.015 |
| baseline__raw     | cb08__sex_pclass_features | extra_trees   |                          0.804 |                        0.807 |                      0.003 |                    0.721 |                  0.7   |               -0.021 |
| baseline__raw     | cb08__sex_pclass_features | xgb           |                          0.826 |                        0.819 |                     -0.007 |                    0.758 |                  0.746 |               -0.012 |

##### Summary

| compare_group             |   test_accuracy_mean_delta_mean |   test_accuracy_mean_delta_min |   test_accuracy_mean_delta_max |   test_f1_mean_delta_mean |   test_f1_mean_delta_min |   test_f1_mean_delta_max |
|:--------------------------|--------------------------------:|-------------------------------:|-------------------------------:|--------------------------:|-------------------------:|-------------------------:|
| cb08__sex_pclass_features |                     0.000714286 |                         -0.007 |                          0.016 |               -0.00885714 |                   -0.021 |                        0 |

</details>

</details>

#### Findings

- Combining two informative features can improve predictive performance, but
  the effect is strongly model-dependent.

- Logistic Regression provides the clearest positive result. Replacing `Sex`
  and `Pclass` with `Sex_Pclass` improved accuracy by +0.016 without changing
  F1. Keeping all three representations produced the same reported
  +0.016 accuracy and unchanged F1.

- The Logistic Regression result demonstrates that a combined representation
  can expose useful predictive structure even when it is constructed entirely
  from information already available to the model. In this case, retaining the
  source features provided no additional measurable benefit at the reported
  precision.

- Decision Tree showed the opposite behavior. Replacing `Sex` and `Pclass`
  reduced accuracy by 0.005 and F1 by 0.010, while adding `Sex_Pclass`
  alongside them produced no measurable change from baseline. For this model,
  preserving the original representations was more useful than replacing them
  with the combined feature.

- KNN and SVC showed no meaningful accuracy improvement and experienced small
  F1 losses. Random Forest was negatively affected under both configurations.

- Extra Trees gained some accuracy from the combined representation, but the
  gain was accompanied by an approximately 0.02 F1 loss and therefore does not
  provide a compelling trade-off.

- XGBoost also showed no useful improvement from either representation.

- The experiment therefore answers the original proof-of-concept question
  positively, but conditionally: combining important features is a potentially
  useful feature-engineering technique, not a transformation that should be
  expected to improve every model.

#### Hypotheses

- A combined categorical feature changes how the relationship between its
  source variables is presented to the model. Rather than requiring the model
  to derive useful combinations from separate inputs, relevant combinations
  become directly represented as feature values.

- Models differ in how much they benefit from this explicit representation.
  Logistic Regression may benefit because a combined categorical feature makes
  joint structure directly available to a linear model that would otherwise
  represent the source features primarily through separate effects.

- Models capable of naturally learning conditional relationships, particularly
  tree-based models, may gain less from an explicit combination because similar
  relationships can already be constructed through their own decision
  structure.

- Replacing the source variables can also remove useful flexibility. The
  Decision Tree result illustrates this distinction: adding the combined
  representation caused no measurable change, while forcing the combined
  representation to replace its source features reduced performance.

- The usefulness of feature combination should therefore be treated as an
  empirical question. Strong individual features can make reasonable
  candidates for combination, but their importance alone does not guarantee
  that their combined representation will be useful.

#### Current recommendation

Feature combination is worth retaining as a feature-engineering technique to
consider when important predictors are identified, particularly when an
explicit joint representation may expose structure that is difficult for the
chosen model to learn directly.

It should be tested rather than applied automatically, and replacement of the
source features should be evaluated separately from adding the combined
representation.

For the current Titanic models, carry `Sex_Pclass` forward only for Logistic
Regression. FE12 and CB08 produce the same reported performance, so the simpler
replacement representation is the current candidate. Retain the original
`Sex` and `Pclass` representation for the remaining models.

No further Sex/Pclass combination experiments are currently warranted. The
purpose of this investigation was to determine whether feature combination can
be useful; the experiments provide sufficient evidence that it can be, while
also demonstrating its model dependence and potential costs.

---

### Feature investigation closure

The feature-combination investigation marks the end of the exploratory
feature-engineering phase of this case study.

Additional experiments are still possible, particularly interactions between
features from unrelated domains. However, the experiments performed so far
already demonstrate the major behaviors this study set out to investigate:
features may be useful as replacements, complementary representations, or
model-specific transformations, while additional combinations frequently show
diminishing returns or introduce redundancy.

At this point, further feature exploration is expected to provide relatively
small additional learning compared with the effort required.

The project therefore moves from exploration to model construction. The
findings from the feature investigations will now be used to assemble a
model-specific feature configuration for each algorithm. These configurations
will be evaluated before the strongest candidates proceed to hyperparameter
tuning.



## Feature Selection

### Overview

The earlier Feature Investigation experiments evaluated individual feature-engineering ideas and their effects on each model. These experiments identified promising representations, but improvements observed in isolation did not guarantee that those representations would remain beneficial when combined.

Feature Selection therefore investigated how to assemble **model-specific feature configurations**, balancing predictive performance, representation complexity, and inference requirements.

Candidate representations were prioritized using the earlier Feature Investigation results and an automated screening helper. These initial rankings guided the order of experiments, while manual evaluation and targeted follow-up tests allowed promising alternatives and feature interactions to be investigated.

The subsequent selection process used two complementary stages:

- **Forward Selection:** Incrementally evaluate promising representations, including alternative preprocessing semantics and potentially useful feature combinations.
- **Backward Pruning:** Reassess the assembled configuration, remove unnecessary representations, and investigate conditional contributions or alternative feature combinations when justified.

Accuracy remained the primary selection metric, reflecting the Titanic competition's evaluation criterion, while F1 served as a secondary measure. Small metric differences were considered alongside model complexity and practical inference requirements.

Unlike the earlier isolated experiments, this stage emphasized **how features behaved together**. Some initially promising representations became detrimental when combined, while others that appeared neutral became useful after changes elsewhere in the configuration.

The objective was not to find an exhaustive global optimum, but to identify well-supported configurations for each model before proceeding to hyperparameter optimization.

### Feature Selection Leaderboard

The following table summarizes the selected configuration for each model.

| Model | Accuracy | F1 | Δ Accuracy vs Raw | Δ F1 vs Raw | Full-context required |
|---|---:|---:|---:|---:|---|
| **Logistic Regression** | **0.841** | **0.787** | +0.055 | +0.074 | No |
| XGBoost | 0.838 | 0.776 | +0.012 | +0.018 | No |
| SVC | 0.836 | 0.774 | +0.009 | +0.014 | Yes |
| KNN | 0.834 | 0.776 | +0.025 | +0.034 | Yes |
| Random Forest | 0.834 | 0.762 | +0.012 | +0.018 | No |
| Extra Trees | 0.831 | 0.767 | +0.027 | +0.046 | Yes |
| Decision Tree | 0.827 | 0.765 | +0.024 | +0.063 | No |

*Models are ordered by cross-validation accuracy, with F1 as the secondary metric. Deltas represent absolute changes relative to each model's raw baseline.*

The leaderboard reflects the best configurations selected during Feature Selection, **not independently evaluated final model performance**. These cross-validation results were used to guide the selection process and may therefore be optimistic estimates of generalization.

Full-context configurations also have different inference requirements from inductive configurations. Their results should be interpreted with those differences in mind.

The following sections document each model's selection process, including the tested alternatives, reasons for retaining or rejecting representations, and the findings that informed the final choices.

### Strategy

Feature Selection was performed independently for each model, using the earlier Feature Investigation results to prioritize promising feature representations.

Rather than exhaustively testing every possible combination, the process followed a **heuristic-guided search**, combining incremental feature selection, backward pruning, and targeted experiments when the results suggested useful alternatives or interactions.

#### Candidate Prioritization

The earlier Feature Investigation results provided an initial ranking of promising feature-engineering experiments for each model.

An automated screening helper identified candidate experiments using the following criteria:

- Cross-validation accuracy improvement of at least **+0.003** relative to the reference baseline.
- F1 decrease no greater than **−0.010**.
- Canonical feature-engineering experiments rather than diagnostic ablations.

These recommendations were used to guide the **order of investigation**, not as strict acceptance criteria.

The search generally prioritized domains whose earlier experiments had produced the strongest results. Within each domain, the best-performing representation was tested first.

Further alternatives were explored according to the results:

- **Promising result with clearly weaker alternatives:** Carry the leading representation forward without extensively testing the remaining options.
- **Unsatisfactory or inconclusive result with competitive alternatives:** Test one or two additional representations from the same domain.
- **Poor result with substantially weaker alternatives:** Deprioritize the remaining representations and proceed to the next domain.

This approach reduced unnecessary experiments while preserving opportunities to investigate competitive representations.

The prioritization was intentionally flexible. Domains could be revisited or investigated earlier when previous feature interactions, unexpected experimental results, or additional hypotheses suggested that they might be useful.

Consequently, the initial rankings served as **search guidance rather than a fixed experimental sequence**.

#### Forward Selection

1. Start from a promising baseline configuration, generally the raw features with Title engineering.
2. Introduce candidate representations according to the initial prioritization and relevant findings from earlier experiments.
3. Compare each candidate against the current accepted configuration, prioritizing **cross-validation accuracy**, with **F1 as a secondary metric**.
4. Carry promising or approximately neutral representations forward when their potential interactions with later features justify further investigation.
5. Reject detrimental additions when the available evidence does not justify further testing, while considering alternative representations or preprocessing semantics where appropriate.

The objective was to assemble a promising model-specific configuration without assuming that features performing well individually would necessarily remain beneficial together.

#### Backward Pruning

1. Start from the completed Forward Selection candidate.
2. Remove individual patches or feature groups to evaluate their contribution within the assembled configuration.
3. Retain removals that improve or approximately preserve performance; restore representations whose removal causes deterioration that justifies retention.
4. Investigate alternative combinations or feature interactions when straightforward removal does not adequately explain the results.
5. Select a configuration considering predictive performance, representation complexity, and inference requirements.

Although pruning generally followed the completed forward candidate, some experiments compared alternative branches against a shared reference rather than sequentially removing one feature at a time.

#### Evaluation and Interpretation

- Reported results are cross-validation means. Differences in accuracy and F1 are expressed as absolute changes, not relative percentages.
- Accuracy is the primary selection metric, reflecting the Titanic competition's evaluation criterion; F1 is secondary.
- Each experiment is compared with its stated reference configuration. A stage's reference is not necessarily the preceding experiment, particularly when alternative branches are investigated.
- Small improvements are treated cautiously; they do not necessarily establish a reliable generalization advantage.
- Feature contributions are **conditional on the surrounding representation**. A feature that performs poorly in one configuration may become useful when combined with others, and vice versa.
- Fitted, batch, and full-context TicketGroupSize approaches are distinguished where relevant. A patch may use TicketGroupSize internally without exposing it as a separate model input.
- Cross-validation results used to guide feature selection are not independent final performance estimates. Generalization should be assessed using data not involved in selection.

The objective was to identify **compact, interpretable, model-specific feature configurations supported by experimental evidence**, rather than simply maximizing the number of engineered features or exhaustively searching all possible combinations.

### Logistic Regression

#### Starting Point

Feature selection started from the raw feature set with **FE05 Title engineering**, which had produced a substantial improvement during the earlier feature-engineering experiments.

| Configuration | Accuracy | F1 |
|---|---:|---:|
| Raw baseline | 0.786 | 0.713 |
| **FS baseline — Title FE05** | **0.825** | **0.765** |

The objective was to determine which additional engineered representations complemented Title, then remove redundant or detrimental features through Backward Pruning.

#### Forward Selection

Previously promising feature representations were introduced incrementally. Small or neutral gains could be retained provisionally to investigate potential interactions with later features.

| Stage | Selected test | Accuracy | F1 | Δ Acc. | Δ F1 | Decision |
|---|---|---:|---:|---:|---:|---|
| Baseline | Title FE05 | 0.825 | 0.765 | — | — | Reference |
| FS01 | + Age CB03 | 0.828 | 0.767 | +0.003 | +0.002 | Carry; CB02 alternative |
| FS02 | + Family FE01 | 0.829 | 0.769 | +0.001 | +0.002 | Carry provisionally |
| FS03 | + Cabin FE04 | 0.834 | 0.777 | +0.005 | +0.008 | Carry |
| FS04 | + TicketGroupSize FE09 fitted | 0.835 | 0.778 | +0.001 | +0.001 | Carry provisionally |
| FS05 | + Fare CB05 fitted | 0.835 | 0.778 | 0.000 | 0.000 | Carry for pruning |
| FS06 | + Sex × Pclass FE12 | 0.833 | 0.770 | -0.002 | -0.008 | Reject |

*Deltas compare each test with the preceding accepted configuration. Additional tests within the same stage are discussed below.*

**Notable decisions**

- **Age:** CB03 (Title + Pclass-imputed continuous Age and Age bins) improved accuracy by 0.003 and F1 by 0.002. CB02 achieved 0.827 / 0.769, producing a small accuracy–F1 trade-off. CB03 was carried forward because accuracy was the primary metric, while CB02 was preserved as an alternative candidate for later investigation.
- **Family:** CB07 produced no accuracy gain and +0.002 F1. FE01, which had also performed well during feature engineering, improved accuracy by 0.001 and F1 by 0.002. FE01 was provisionally selected for further testing.
- **Cabin:** FE04 improved accuracy by 0.005 and F1 by 0.008, the largest marginal improvement after the starting baseline. Given this comparatively strong result and FE04's earlier performance, additional Cabin variants were deprioritized in favor of exploring the remaining domains.
- **Ticket:** FE09 batch and fitted both improved accuracy and F1 by 0.001; full-context preserved accuracy and improved F1 by 0.001. Fitted semantics were preferred because they matched the best observed performance without requiring full prediction context.
- **Fare:** FE08 reduced accuracy/F1 by 0.003/0.004, while CB05 full-context reduced both by 0.002. CB05 fitted was neutral and was retained only to investigate its contribution during pruning.
- **Sex × Pclass:** Both FE12 and CB08 reduced performance. FE12 produced 0.833 / 0.770, while CB08 had slightly larger losses. Both were rejected.

**Forward candidate:** Title FE05 + Age CB03 + Family FE01 + Cabin FE04 + Ticket FE09 fitted + Fare CB05 fitted.

**Result:** 0.835 accuracy / 0.778 F1.

#### Backward Pruning

Backward Pruning tested whether the provisionally retained representations remained useful in the completed forward candidate.

Accepted removals were carried into subsequent experiments. Rejected removals were evaluated against the retained configuration.

| Stage | Selected test | Accuracy | F1 | Δ Acc. | Δ F1 | Decision |
|---|---|---:|---:|---:|---:|---|
| Forward candidate | — | 0.835 | 0.778 | — | — | Reference |
| PR01 | Remove engineered Family | 0.835 | 0.779 | 0.000 | +0.001 | Remove |
| PR02 | Remove FE09 TicketGroupSize | 0.837 | 0.782 | +0.002 | +0.003 | Remove |
| PR03 | Remove Fare domain | **0.841** | **0.787** | +0.004 | +0.005 | Remove |
| PR04 | Remove CB03 Age engineering | 0.824 | 0.768 | -0.017 | -0.019 | Keep CB03 |
| PR05 | Remove Cabin FE04 | 0.832 | 0.772 | -0.009 | -0.015 | Keep Cabin |
| PR06 | Remove Title FE05 | 0.804 | 0.734 | -0.037 | -0.053 | Keep Title |
| PR07 | Remove raw SibSp + Parch | 0.800 | 0.737 | -0.041 | -0.050 | Keep raw Family |
| PR08 | Remove all Age representations | 0.820 | 0.762 | -0.021 | -0.025 | Keep Age |

*Deltas compare each experiment with its reference configuration: the latest accepted candidate, not necessarily the preceding table row. Additional PR08 tests are discussed below.*

**Key pruning findings**

**Family and TicketGroupSize**

Removing FE01's engineered Family representation preserved accuracy and slightly improved F1. Removing FE09 TicketGroupSize afterward improved accuracy by another 0.002 and F1 by 0.003.

However, removing raw SibSp and Parch from the later pruned configuration caused substantial losses (−0.041 accuracy / −0.050 F1).

Thus, FamilySize and IsAlone were unnecessary in the final representation, while the original family variables remained valuable.

**Fare — conditional representation effects**

Fare produced one of the most informative pruning results:

| Raw Fare | Fare / TicketGroupSize | Accuracy | F1 |
|---|---|---:|---:|
| Yes | Yes | 0.837 | 0.782 |
| Yes | No | 0.832 | 0.775 |
| No | Yes | 0.836 | 0.783 |
| **No** | **No** | **0.841** | **0.787** |

Removing only Fare/TicketGroupSize reduced performance, while removing raw Fare alone produced a small accuracy–F1 trade-off. Removing both achieved the best result.

The engineered Fare representation therefore had conditional value, but the complete Fare domain was detrimental to the selected configuration.

**Age**

CB03 became considerably more important after pruning. Removing it reduced accuracy by 0.017 and F1 by 0.019, compared with its initial forward-selection gains of only +0.003/+0.002.

Because CB02 had been preserved as a competitive alternative during FS01, it was reconsidered in the reduced configuration. Replacing CB03 with CB02 achieved 0.832 accuracy / 0.777 F1, supporting CB03 as the stronger representation in the final context.

PR08 then investigated whether the model needed all its remaining Age information:

- **Remove all Age representations:** 0.820 accuracy / 0.762 F1 (−0.021 / −0.025).
- **Remove continuous Age while retaining Age bins:** 0.818 accuracy / 0.755 F1 (−0.023 / −0.032).

Both configurations performed worse than the retained candidate, supporting CB03's combination of continuous and binned Age.

**Cabin and Title**

Removing Cabin FE04 reduced accuracy by 0.009 and F1 by 0.015.

Removing Title FE05 caused the largest engineered-feature pruning loss: −0.037 accuracy and −0.053 F1.

Both representations were retained.

#### Final Selection

| Configuration | Accuracy | F1 |
|---|---:|---:|
| Raw baseline | 0.786 | 0.713 |
| FS baseline — Title FE05 | 0.825 | 0.765 |
| Forward candidate | 0.835 | 0.778 |
| **Final pruned candidate** | **0.841** | **0.787** |

**Selected representations**

- **FE05 — Title**
- **CB03 — Age:** Title + Pclass-based imputation, continuous Age, and Age bins
- **FE04 — Cabin**
- **Raw SibSp and Parch**, alongside remaining raw predictors not explicitly removed

**Removed or rejected representations:** FE01 FamilySize/IsAlone, FE09 TicketGroupSize, raw Fare, engineered Fare/TicketGroupSize, and Sex × Pclass.

**Improvement over raw baseline:** +0.055 accuracy / +0.074 F1.

The final configuration also improved upon the forward candidate by +0.006 accuracy and +0.009 F1 while using fewer representations.

#### Interpretation

Logistic Regression demonstrated that feature contributions can change substantially depending on the surrounding feature set.

Three findings were particularly informative:

1. **Marginal contributions changed after pruning.** CB03 Age initially provided only a small gain, but became substantially more important in the reduced configuration.
2. **Original and engineered representations were not interchangeable.** FamilySize/IsAlone could be removed, while retaining SibSp and Parch was important. Keeping the original variables may allow independent linear coefficients that the compressed FamilySize representation cannot express in the same way.
3. **Redundant or competing representations could reduce performance.** The Fare experiments showed that individually useful representations did not necessarily improve the model when retained together.

Overall, Logistic Regression benefited from both combining complementary representations and removing unnecessary ones. Backward Pruning was particularly valuable: it improved performance beyond the forward candidate while producing a smaller final feature set.

### Support Vector Classifier (SVC)

#### Starting Point

Feature selection started from the raw feature set with **FE05 Title engineering**, which had produced the strongest SVC result during the earlier feature-engineering experiments.

| Configuration | Accuracy | F1 |
|---|---:|---:|
| Raw baseline | 0.827 | 0.760 |
| **FS baseline — Title FE05** | **0.834** | **0.771** |

Unlike Logistic Regression, relatively few engineered representations had shown clear benefits for SVC. The selection process therefore prioritized the most promising candidates while exploring alternative representations when earlier results justified doing so.

#### Forward Selection

Feature representations were tested incrementally against the latest accepted configuration. Small improvements could be carried provisionally, while detrimental additions were rejected.

| Stage | Selected test | Accuracy | F1 | Δ Acc. | Δ F1 | Decision |
|---|---|---:|---:|---:|---:|---|
| Baseline | Title FE05 | 0.834 | 0.771 | — | — | Reference |
| FS01 | + Age CB02 | 0.835 | 0.773 | +0.001 | +0.002 | Carry; CB03 alternative |
| FS02 | + TicketGroupSize FE09 full-context | 0.834 | 0.773 | -0.001 | 0.000 | Reject |
| FS03 | + Family CB07 | 0.833 | 0.770 | -0.002 | -0.003 | Reject |
| FS04 | + Fare FE10 full-context | **0.836** | **0.774** | +0.001 | +0.001 | Carry |
| FS05 | + Cabin FE04 | 0.834 | 0.772 | -0.002 | -0.002 | Reject |
| FS06 | + Sex × Pclass CB08 | 0.832 | 0.765 | -0.004 | -0.009 | Reject |

*Deltas compare each test against the latest accepted configuration. Additional experiments within each stage are discussed below.*

**Notable decisions**

- **Age:** CB02 and CB03 both achieved 0.835 accuracy / 0.773 F1, improving the Title baseline by +0.001/+0.002. CB02 was carried forward because it offered a simpler representation, while CB03 remained a competitive alternative with equivalent measured performance.

- **Ticket:** FE09 fitted reduced performance to 0.829 / 0.768, while FE09 full-context reached 0.834 / 0.773. Although TicketGroupSize had performed well in earlier isolated experiments, neither approach improved the assembled Title + Age configuration. FE09 was rejected as an additional model input.

- **Family:** CB07 had previously shown a small positive result and was tested to investigate whether Family engineering became useful alongside Title and Age. It reduced accuracy by 0.002 and F1 by 0.003, so it was rejected.

- **Fare:** FE10 fitted reduced accuracy and F1 by 0.003, while FE08 Fare/FamilySize reduced them by 0.001 and 0.002. FE10 full-context was the only tested Fare representation to improve both metrics (+0.001/+0.001). It was carried forward provisionally, despite the small gain, to determine whether the improvement survived pruning.

- **Cabin:** Because earlier Cabin representations had produced similarly weak results, FE04 was selected as a representative test of the broader Cabin information. Its addition reduced accuracy and F1 by 0.002, so further Cabin exploration was deprioritized.

- **Sex × Pclass:** CB08 reduced accuracy by 0.004 and F1 by 0.009. FE12 performed worse (−0.005/−0.014). Neither representation justified retention.

**Forward candidate:** Title FE05 + Age CB02 + Fare FE10 full-context, alongside the remaining raw predictors.

**Result:** 0.836 accuracy / 0.774 F1.

#### Backward Pruning

Backward Pruning evaluated whether the retained engineered representations remained useful in the completed forward candidate.

Because most additions had already been rejected during Forward Selection, pruning focused on testing whether the selected Age, Fare, and Title representations could be simplified or removed.

| Stage | Selected test | Accuracy | F1 | Δ Acc. | Δ F1 | Decision |
|---|---|---:|---:|---:|---:|---|
| Forward candidate | — | **0.836** | **0.774** | — | — | Reference |
| PR01 | Remove entire Fare domain | 0.834 | 0.770 | -0.002 | -0.004 | Keep Fare |
| PR02 | Remove continuous/imputed Age, retain bins | 0.833 | 0.769 | -0.003 | -0.005 | Keep complete CB02 |
| PR03 | Remove Title FE05 | 0.831 | 0.767 | -0.005 | -0.007 | Keep Title |

*Deltas compare each experiment against the complete forward candidate. Additional PR02 experiments are discussed below.*

**Key pruning findings**

**Fare — full-context improvement versus simplicity**

The result without FE10 was already available from Forward Selection. Pruning therefore investigated whether removing Fare entirely could improve performance.

| Fare representation | Accuracy | F1 |
|---|---:|---:|
| Raw Fare | 0.835 | 0.773 |
| **Raw Fare + FE10 full-context** | **0.836** | **0.774** |
| No Fare | 0.834 | 0.770 |

Removing the entire Fare domain reduced accuracy by 0.002 and F1 by 0.004, supporting the retention of Fare information.

FE10 full-context provided only +0.001 accuracy / +0.001 F1 beyond raw Fare. Although this was the best measured configuration, the simpler raw-Fare alternative remained competitive because it avoided FE10's full-context TicketGroupSize requirement.

**Age — complementary representations**

PR02 investigated whether the complete CB02 representation was necessary:

- **Remove continuous Title-imputed Age, retain bins:** 0.833 accuracy / 0.769 F1 (−0.003/−0.005).
- **Remove the entire Age domain:** 0.834 accuracy / 0.771 F1 (−0.002/−0.003).

Both performed worse than the forward candidate.

Notably, retaining only Age bins performed slightly worse than removing Age altogether. This suggests that the bins were not independently beneficial in the tested configuration, while the combined continuous and binned representation performed best.

CB02 was therefore retained without modification.

**Title**

Removing Title FE05 reduced accuracy by 0.005 and F1 by 0.007, the largest pruning loss among the selected engineered domains.

This contribution was smaller than Title's original improvement over raw SVC (+0.007/+0.011), suggesting that its marginal predictive value decreased after Age and Fare engineering were introduced.

Because CB02 also uses Title internally for Age imputation, some information overlap is plausible. However, the experiments do not establish the underlying mechanism.

Title remained useful as an explicit model input and was retained.

#### Final Selection

| Configuration | Accuracy | F1 |
|---|---:|---:|
| Raw baseline | 0.827 | 0.760 |
| FS baseline — Title FE05 | 0.834 | 0.771 |
| **Final selected candidate** | **0.836** | **0.774** |

**Selected representations**

- **FE05 — Title**
- **CB02 — Age:** Title-based imputation, continuous Age, and Age bins
- **Raw Fare + FE10 — Fare/TicketGroupSize:** Full-context semantics
- Remaining raw predictors not explicitly removed or replaced

**Rejected representations:** FE09 TicketGroupSize as an additional input, Family engineering, Cabin engineering, and Sex × Pclass.

**Improvement over raw baseline:** +0.009 accuracy / +0.014 F1.

**Alternative configuration:** Title FE05 + Age CB02 + raw Fare, without FE10, achieved 0.835 accuracy / 0.773 F1. It remains a competitive inductive alternative when the full prediction context is unavailable or undesirable.

#### Interpretation

SVC showed comparatively limited benefits from the explored feature-engineering representations.

Three findings stood out:

1. **Forward Selection performed most of the filtering.** TicketGroupSize, Family, Cabin, and Sex × Pclass failed to improve the assembled configuration. Every retained representation survived Backward Pruning.
2. **Age benefited from combining representations.** Continuous Title-imputed Age and Age bins performed better together than either the bins alone or the complete removal of Age.
3. **Predictive gains had practical trade-offs.** FE10 full-context produced the best measured performance, but its advantage over raw Fare alone was only +0.001 accuracy / +0.001 F1, making the simpler alternative worth preserving.

SVC's limited improvement is consistent with the possibility that its existing feature representation already captured much of the useful predictive structure. However, the experiments do not establish whether this reflects the model's capabilities or the particular engineered features investigated.

Overall, SVC favored a conservative feature configuration. Forward Selection identified a small set of useful representations, and Backward Pruning confirmed their contribution without producing additional improvements.

The final candidate reached **0.836 accuracy / 0.774 F1**, compared with 0.827 / 0.760 for the raw baseline.

### Random Forest

#### Starting Point

Feature selection started from the raw feature set with **FE05 Title engineering**, which had produced the strongest general-purpose Random Forest result during earlier feature-engineering experiments.

| Configuration | Accuracy | F1 |
|---|---:|---:|
| Raw baseline | 0.822 | 0.744 |
| **FS baseline — Title FE05** | **0.832** | **0.768** |

Random Forest had shown limited benefits from most engineered representations. However, earlier Age and Fare experiments suggested that their contributions might depend on the surrounding features.

Forward Selection therefore prioritized these domains, while Backward Pruning investigated whether removing or replacing existing representations could produce a better configuration.

#### Forward Selection

Previously promising Age and Fare representations were tested against the Title baseline.

| Stage | Selected test | Accuracy | F1 | Δ Acc. | Δ F1 | Decision |
|---|---|---:|---:|---:|---:|---|
| Baseline | Title FE05 | **0.832** | **0.768** | — | — | Reference |
| FS01 | + Age CB03 | 0.831 | 0.764 | -0.001 | -0.004 | Reject |
| FS02 | + Fare CB06 fitted | 0.832 | 0.766 | 0.000 | -0.002 | Reject |

*Deltas compare each test against the Title baseline. Additional experiments within each stage are discussed below.*

**Notable decisions**

- **Age:** CB03 and CB02 were tested because they had previously been among Random Forest's more promising Age representations. CB03 reached 0.831 accuracy / 0.764 F1, while CB02 reached 0.828 / 0.760. Neither improved the Title baseline, so both were rejected as additions to the current configuration.

- **Fare:** FE10 full-context reduced accuracy by 0.004 and F1 by 0.009. CB06 fitted preserved accuracy but reduced F1 by 0.002. Neither provided a reason to increase representation complexity, so both were rejected.

**Forward candidate:** Title FE05 with the remaining raw features.

**Result:** 0.832 accuracy / 0.768 F1.

Unlike Logistic Regression and SVC, Random Forest did not benefit from assembling additional engineered representations during Forward Selection.

#### Backward Pruning

Although Forward Selection found no beneficial additions, earlier Age × Fare experiments had suggested that removing Fare could improve some Random Forest configurations.

This justified investigating feature removal and reconsidering CB03 under different representation contexts.

| Stage | Selected test | Accuracy | F1 | Δ Acc. | Δ F1 | Decision |
|---|---|---:|---:|---:|---:|---|
| Forward candidate | Title FE05 | 0.832 | 0.768 | — | — | Reference |
| PR01 | Remove raw Fare | 0.832 | 0.767 | 0.000 | -0.001 | No improvement |
| PR02 | Add CB03 without Fare | 0.829 | 0.766 | -0.003 | -0.002 | Reject |
| PR03 | Remove Title and Fare, retain CB03 | **0.834** | 0.762 | +0.002 | -0.006 | Select for accuracy |

*Deltas compare each configuration against the original Title-based forward candidate, allowing the alternative representations to be evaluated against the same reference.*

**Key pruning findings**

**Fare — context-dependent contribution**

Removing raw Fare from the Title baseline preserved accuracy but slightly reduced F1:

| Configuration | Accuracy | F1 |
|---|---:|---:|
| Title + raw Fare | 0.832 | 0.768 |
| Title without Fare | 0.832 | 0.767 |

Fare was therefore not generally detrimental to Random Forest. Its earlier negative effects appeared to depend on the other representations present.

**Age — reconsidering a rejected candidate**

CB03 had been rejected during Forward Selection because it reduced performance when added to Title.

However, earlier experiments suggested that CB03 might behave differently without Fare. It was therefore reconsidered after Fare removal.

Adding CB03 while retaining Title but excluding Fare reached 0.829 accuracy / 0.766 F1, remaining below the original Title baseline.

Removing Fare alone was consequently insufficient to make CB03 beneficial.

**Title, Age, and Fare — combined representation change**

A final targeted experiment reproduced the previously promising configuration using CB03 without raw Fare or Title as an explicit predictor.

| Configuration | Accuracy | F1 |
|---|---:|---:|
| Title baseline | 0.832 | **0.768** |
| Title + CB03 + Fare | 0.831 | 0.764 |
| Title + CB03, without Fare | 0.829 | 0.766 |
| **CB03, without Title or Fare** | **0.834** | 0.762 |

The last configuration achieved the highest Random Forest accuracy observed during Feature Selection.

This revealed an important conditional relationship:

- CB03 reduced performance when added to the Title baseline.
- Removing Fare alone did not make CB03 beneficial.
- Removing both Fare and Title as explicit predictors allowed the CB03 configuration to achieve higher accuracy.

The result also reproduced the earlier Age/Fare ablation finding, supporting its consistency within the existing experimental setup.

**Title remained involved indirectly:** CB03 still used Title alongside Pclass for Age imputation, even though Title was no longer supplied as a separate model input.

#### Final Selection

Random Forest produced two competitive configurations with different metric priorities.

| Configuration | Accuracy | F1 | Characteristic |
|---|---:|---:|---|
| Title FE05 + otherwise raw features | 0.832 | **0.768** | Higher F1 |
| **Age CB03, without Title or Fare** | **0.834** | 0.762 | Higher accuracy |

Because accuracy was the primary selection metric, the CB03 configuration was selected as the final candidate.

**Selected representations**

- **CB03 — Age:** Title + Pclass-based imputation, continuous Age, and Age bins
- Remaining raw predictors, excluding Fare and Title as a separate input

**Removed or rejected representations:** Title as an explicit predictor, raw Fare, additional Fare engineering, and Age CB02.

| Configuration | Accuracy | F1 |
|---|---:|---:|
| Raw baseline | 0.822 | 0.744 |
| FS baseline — Title FE05 | 0.832 | **0.768** |
| **Final accuracy-oriented candidate** | **0.834** | 0.762 |

**Improvement over raw baseline:** +0.012 accuracy / +0.018 F1.

Relative to the Title baseline, the final configuration improved accuracy by 0.002 while reducing F1 by 0.006.

**Alternative configuration:** Title FE05 with the otherwise raw feature set remains a competitive candidate when F1 is prioritized or a simpler feature representation is preferred.

#### Interpretation

Random Forest benefited more from selecting between alternative feature representations than from accumulating additional engineered features.

Three findings stood out:

1. **Useful representations did not necessarily combine well.** Title and CB03 Age each supported competitive configurations, but combining them reduced performance relative to the Title baseline.
2. **Feature removal changed the value of other representations.** CB03 achieved its highest accuracy only after both Fare and Title were removed as explicit predictors.
3. **Feature construction and model inputs are distinct.** Title remained useful for CB03's Age imputation even though it was excluded as a separate predictor.

These results indicate that feature contributions were conditional on the surrounding representation. They do not establish the underlying mechanism or imply that Random Forest generally performs better without Fare or Title.

Unlike Logistic Regression, where Backward Pruning simplified a larger forward candidate, Random Forest's pruning stage identified a different feature configuration altogether.

The final candidate reached **0.834 accuracy / 0.762 F1**, while the Title-based alternative retained a slightly higher F1 of 0.768.

The accuracy difference was small, so both configurations remain meaningful candidates for later hyperparameter optimization and independent evaluation.

### K-Nearest Neighbors (KNN)

#### Starting Point

Feature selection started from the raw feature set with **FE05 Title engineering**, which had produced one of KNN's strongest results during feature engineering.

| Configuration | Accuracy | F1 |
|---|---:|---:|
| Raw baseline | 0.809 | 0.742 |
| **FS baseline — Title FE05** | **0.822** | **0.760** |

Unlike SVC and Random Forest, KNN had shown promising results from several engineered representations, particularly Fare/TicketGroupSize and Deck. Direct TicketGroupSize had also shown smaller, context-dependent benefits.

Forward Selection prioritized these representations, followed by Family engineering. Backward Pruning would then test whether their contributions remained useful in combination.

#### Forward Selection

| Stage | Selected test | Accuracy | F1 | Δ Acc. | Δ F1 | Decision |
|---|---|---:|---:|---:|---:|---|
| Baseline | Title FE05 | 0.822 | 0.760 | — | — | Reference |
| FS01 | + Fare FE10 full-context | 0.831 | 0.771 | +0.009 | +0.011 | Carry |
| FS02 | + Cabin FE03 Deck | 0.832 | 0.768 | +0.001 | -0.003 | Carry provisionally |
| FS03 | + Ticket FE09 full-context | **0.834** | **0.776** | +0.002 | +0.008 | Carry |
| FS04 | + Family FE01 | 0.829 | 0.771 | -0.005 | -0.005 | Reject |

*Deltas compare each test with the latest accepted configuration. Other experiments within each stage are discussed below.*

**Notable decisions**

- **Fare:** FE10 full-context was prioritized because of its strong earlier results. It improved accuracy by 0.009 and F1 by 0.011, making it a clear candidate for retention.

- **Cabin:** FE03 Deck improved accuracy by 0.001 but reduced F1 by 0.003. Despite this mixed result, **Deck was carried provisionally** to investigate possible interactions with later features. The broader FE04 Cabin representation performed worse (0.827 / 0.764), so FE03 was preferred.

- **Ticket:** Adding FE09 full-context improved accuracy by 0.002 and F1 by 0.008. This was particularly interesting because FE10 already used TicketGroupSize indirectly to normalize Fare. Adding FE09 showed that TicketGroupSize could provide additional information as a separate feature. 

- **Family:** Earlier Family × Ticket experiments had suggested a possible benefit from combining these domains, justifying another test despite Family's generally weak isolated results. FE01 reduced accuracy and F1 by 0.005; CB07 reduced both by 0.006. Neither was carried forward.

**Forward candidate:** Title FE05 + Fare FE10 full-context + Cabin FE03 Deck + Ticket FE09 full-context.

**Result:** 0.834 accuracy / 0.776 F1.

#### Backward Pruning

Backward Pruning evaluated whether each retained representation remained useful after the complete forward assembly.

| Stage | Selected test | Accuracy | F1 | Δ Acc. | Δ F1 | Decision |
|---|---|---:|---:|---:|---:|---|
| Forward candidate | — | **0.834** | **0.776** | — | — | Reference |
| PR01 | Remove Deck FE03 | 0.827 | 0.771 | -0.007 | -0.005 | Keep Deck |
| PR02 | Remove Fare FE10 | 0.828 | 0.766 | -0.006 | -0.010 | Keep FE10 |
| PR03 | Remove Title FE05 | 0.825 | 0.766 | -0.009 | -0.010 | Keep Title |
| Existing FS02 | Remove TicketGroupSize FE09 | 0.832 | 0.768 | -0.002 | -0.008 | Keep FE09 |

*All deltas compare against the complete forward candidate. The existing FS02 result provides the comparison without FE09, so no separate pruning experiment was necessary.*

**Deck × TicketGroupSize interaction**

Deck's contribution changed substantially after TicketGroupSize was introduced.

During Forward Selection, Deck improved accuracy by only 0.001 while reducing F1 by 0.003. However, removing Deck from the completed candidate reduced accuracy by 0.007 and F1 by 0.005.

The experiments provided all four combinations needed to examine this relationship:

| Deck | Direct FE09 TicketGroupSize | Accuracy | F1 |
|---|---|---:|---:|
| No | No | 0.831 | 0.771 |
| Yes | No | 0.832 | 0.768 |
| No | Yes | 0.827 | 0.771 |
| **Yes** | **Yes** | **0.834** | **0.776** |

*All configurations retain Title FE05 and Fare FE10 full-context.*

Without Deck, adding TicketGroupSize reduced accuracy by 0.004 and left F1 unchanged. With Deck, it improved accuracy by 0.002 and F1 by 0.008.

The resulting **interaction contrasts were +0.006 accuracy and +0.008 F1**, showing that the measured contribution of one representation depended on the presence of the other.

This was the strongest reason to retain Deck despite its initially mixed result. Had we rejected it immediately during Forward Selection, we would not have discovered this combination through the planned sequence.

The experiments establish the predictive interaction, but not its mechanism. A plausible explanation is that Deck and TicketGroupSize jointly improve KNN's neighborhood structure; confirming that would require examining distances or nearest-neighbor composition.

**Family without Deck**

Because Family engineering had performed poorly in the completed candidate, a targeted experiment tested whether its contribution changed when Deck was absent.

| Configuration | Accuracy | F1 |
|---|---:|---:|
| Complete forward candidate | **0.834** | **0.776** |
| Without Deck | 0.827 | 0.771 |
| Without Deck, with Family FE01 | 0.829 | 0.774 |
| With Deck and Family FE01 | 0.829 | 0.771 |

Without Deck, FE01 improved accuracy by 0.002 and F1 by 0.003 relative to the corresponding configuration without Family engineering.

However, replacing Deck with FE01 remained inferior to the complete candidate (−0.005 accuracy / −0.002 F1). The result revealed another context-dependent contribution but did not justify retaining Family engineering.

**Fare, Title, and TicketGroupSize**

The remaining pruning results supported retaining all three representations:

- **Fare FE10:** Removing it reduced accuracy by 0.006 and F1 by 0.010. Direct TicketGroupSize therefore did not replace the value of normalized Fare.
- **Title FE05:** Removing it reduced accuracy by 0.009 and F1 by 0.010, the largest accuracy loss among the pruning tests.
- **Ticket FE09:** The earlier FS02 configuration already showed that removing FE09 reduced accuracy by 0.002 and F1 by 0.008.

No removal improved the complete forward candidate.

#### Final Selection

| Configuration | Accuracy | F1 |
|---|---:|---:|
| Raw baseline | 0.809 | 0.742 |
| FS baseline — Title FE05 | 0.822 | 0.760 |
| **Final selected candidate** | **0.834** | **0.776** |

**Selected representations**

- **FE05 — Title**
- **FE10 — Fare/TicketGroupSize:** Full-context semantics
- **FE03 — Deck**
- **FE09 — TicketGroupSize:** Full-context semantics, included as a separate model input
- Remaining raw predictors not explicitly replaced or removed

**Rejected representations:** FE04 broader Cabin engineering and FE01/CB07 Family engineering.

**Improvement over raw baseline:** +0.025 accuracy / +0.034 F1.

Relative to the Title baseline, the final configuration improved accuracy by 0.012 and F1 by 0.016.

Unlike Logistic Regression, KNN did not benefit from removing any of the provisionally retained representations.

**Inference requirement:** Both FE10 and FE09 use full-context TicketGroupSize. The final configuration therefore depends on the availability and appropriate use of prediction-population context. It should not be treated as interchangeable with a purely fitted, inductive implementation.

#### Interpretation

KNN benefited from combining engineered representations, with **Deck × TicketGroupSize** providing the clearest example of a conditional contribution.

Three findings stood out:

1. **Provisional retention revealed a useful interaction.** Deck's initial accuracy gain was small and accompanied by an F1 loss. Its contribution became substantially more favorable after TicketGroupSize was introduced.
2. **Positive contributions depended on the surrounding features.** Family FE01 improved the configuration without Deck but reduced performance when Deck was present. A locally beneficial addition was not necessarily part of the best overall configuration.
3. **Related representations were not interchangeable.** Fare/TicketGroupSize and TicketGroupSize both contributed to the completed candidate, despite sharing underlying ticket information.

These findings are consistent with KNN's sensitivity to feature representation: adding or removing features changes distances between observations and can alter which neighbors influence predictions. However, the experiments measured predictive outcomes rather than directly investigating distance geometry, so this remains an explanatory hypothesis.

Overall, KNN demonstrated why Forward Selection and Backward Pruning are complementary. Forward Selection assembled a promising configuration, including a provisionally retained feature, while Backward Pruning confirmed its value and revealed a conditional relationship associated with its improved contribution.

The final candidate achieved **0.834 accuracy / 0.776 F1**, improving on the raw baseline without hyperparameter tuning.

### XGBoost (XGB)

#### Starting Point

Feature selection started from the raw feature set with **FE05 Title engineering**, which had produced one of XGBoost's strongest improvements during the earlier feature-engineering experiments.

| Configuration | Accuracy | F1 |
|---|---:|---:|
| Raw baseline | 0.826 | 0.758 |
| **FS baseline — Title FE05** | **0.836** | **0.772** |


#### Forward Selection

Earlier experiments had also identified promising results from Cabin, Fare, and Family × TicketGroupSize combinations. The objective was to determine whether these benefits remained useful alongside Title and whether additional representations could complement one another.

##### Experiment summary

| Stage | Representative test | Accuracy | F1 | Δ Acc. | Δ F1 | Decision |
|---|---|---:|---:|---:|---:|---|
| Baseline | FE05 Title | 0.836 | 0.772 | — | — | Reference |
| FS01 | + FE04 Cabin | 0.831 | 0.766 | −0.005 | −0.006 | Reject |
| FS02 | + CB07 Family | 0.831 | 0.767 | −0.005 | −0.005 | Reject |
| FS03 | + FE09 TicketGroupSize fitted | 0.837 | 0.774 | +0.001 | +0.002 | Carry; full-context alternative |
| FS04 | + CB07 Family with FE09 fitted | 0.836 | 0.774 | −0.001 | 0.000 | Reject Family |
| FS05 | + FE08 FarePerFamilyMember with FE09 fitted | 0.837 | 0.775 | 0.000 | +0.001 | Retain as alternative |
| FS06 | + CB01 Age with FE09 fitted, without FE08 | **0.838** | **0.776** | +0.001 | +0.002 | Carry; final forward candidate |

*FS01–FS03 compare against the Title baseline, except FS03's FE09 addition, which also uses that baseline. FS04 and FS05 compare against Title + FE09 fitted (FS03). FS06 compares against FS03 without FE08. Additional configurations within each stage are discussed below.*

##### Notable decisions

**Cabin — FS01**

FE04 Cabin was tested because it had previously improved XGBoost during feature engineering. However, adding it to Title reduced accuracy by 0.005 and F1 by 0.006.

Its earlier benefit did not transfer to the stronger Title-based configuration, so FE04 was rejected.

**Family — FS02 and FS04**

CB07 Family initially reduced accuracy and F1 by 0.005 when added to Title.

However, earlier feature-engineering experiments had suggested a possible Family × TicketGroupSize interaction. Family was therefore reconsidered during FS04 alongside both FE09 alternatives.

| Configuration | Accuracy | F1 |
|---|---:|---:|
| Title + FE09 fitted | **0.837** | 0.774 |
| + CB07 Family | 0.836 | 0.774 |
| Title + FE09 full-context | **0.836** | **0.777** |
| + CB07 Family | 0.829 | 0.768 |

Family failed to improve either TicketGroupSize configuration. The earlier positive interaction therefore did not provide a useful gain in the tested Title-based configurations.

CB07 was rejected.

**TicketGroupSize — FS03**

FE09 was tested with fitted and full-context semantics.

| Configuration | Accuracy | F1 |
|---|---:|---:|
| Title baseline | 0.836 | 0.772 |
| **+ FE09 fitted** | **0.837** | 0.774 |
| + FE09 full-context | 0.836 | **0.777** |

Both alternatives offered small improvements but favored different metrics.

**FE09 fitted was carried forward** because it achieved higher accuracy, our primary metric, and supported simpler inductive inference. Full-context remained a competitive alternative because of its higher F1 and was reconsidered after Age engineering.

**Fare — FS05**

Fare engineering was investigated using CB05 and FE10 under fitted and full-context TicketGroupSize semantics. FE08 FarePerFamilyMember was also explored.

CB05 fitted was particularly detrimental, reaching 0.823 accuracy / 0.759 F1. Other Fare representations produced mixed or negligible improvements.

The strongest candidate was **FE08 combined with FE09 fitted**:

| Configuration | Accuracy | F1 |
|---|---:|---:|
| FS03 — Title + FE09 fitted | 0.837 | 0.774 |
| FS05 — Title + FE09 fitted + FE08 | 0.837 | **0.775** |

FE08 preserved accuracy and improved F1 by 0.001. Although small, this was a positive marginal contribution, so the configuration remained a reasonable alternative rather than being conclusively rejected.

Its compatibility with Age engineering was subsequently investigated through additional FS06 experiments.

**Age — FS06**

Age engineering was tested after FE09 fitted had been selected as the provisional reference.

| Configuration | Accuracy | F1 |
|---|---:|---:|
| FS03 — Title + FE09 fitted | 0.837 | 0.774 |
| + FE06 Title-based Age imputation | 0.832 | 0.767 |
| **+ CB01 continuous Age and Age bins** | **0.838** | **0.776** |

FE06 reduced accuracy by 0.005 and F1 by 0.007.

CB01 improved accuracy by 0.001 and F1 by 0.002, so it was carried forward.

**Additional FS06 tests — retaining FE08**

Follow-up experiments investigated whether the small initial benefit from FE08 survived when Age engineering was added.

| Configuration | Accuracy | F1 | Δ Acc. vs FS05 | Δ F1 vs FS05 |
|---|---:|---:|---:|---:|
| FS05 — Title + FE09 fitted + FE08 | 0.837 | 0.775 | — | — |
| + FE06 Age | 0.836 | 0.774 | −0.001 | −0.001 |
| + CB01 Age | 0.833 | 0.769 | −0.004 | −0.006 |
| **Title + FE09 fitted + CB01, without FE08** | **0.838** | **0.776** | — | — |

*The additional FS06 experiment reports use FS03 as their reference. The deltas above are recalculated against FS05 to isolate the marginal effect of adding Age while FE08 is present.*

FE08 had initially improved F1 slightly, but neither Age representation improved the configuration when FE08 was retained.

Most notably, CB01 was beneficial without FE08 (+0.001 accuracy / +0.002 F1) but detrimental with FE08 (−0.004 accuracy / −0.006 F1).

This indicates a **negative conditional interaction between FE08 and CB01** in the tested configurations. It does not establish the underlying mechanism or imply that FE08 is universally detrimental.

The configuration without FE08 achieved higher accuracy and F1 while using fewer engineered representations, so FE08 was excluded from the completed forward candidate.

##### Forward Selection result

**Selected configuration:**

- **FE05 — Title**
- **FE09 — TicketGroupSize**, fitted semantics
- **CB01 — Age**, continuous Age and Age bins
- Remaining raw predictors, except where explicitly modified or replaced

| Configuration | Accuracy | F1 |
|---|---:|---:|
| Starting configuration — Title FE05 | 0.836 | 0.772 |
| **Completed forward candidate** | **0.838** | **0.776** |

Forward Selection improved accuracy by 0.002 and F1 by 0.004 over the Title baseline.

The main finding was not simply that CB01 and FE09 provided small individual gains. Their usefulness depended on the surrounding feature representation: CB01 complemented FE09 but performed worse when FE08 was also retained.

The completed candidate was carried into Backward Pruning to verify whether all three selected representations remained necessary.

#### Backward Pruning

Backward Pruning evaluated whether the selected representations remained useful after completing Forward Selection.

The candidate contained FE05 Title, FE09 TicketGroupSize fitted, and CB01 Age engineering. Each representation was tested for removal to determine whether it still contributed to the assembled configuration.

| Stage | Selected test | Accuracy | F1 | Δ Acc. | Δ F1 | Decision |
|---|---|---:|---:|---:|---:|---|
| Forward candidate | Title + FE09 fitted + CB01 | **0.838** | **0.776** | — | — | Reference |
| PR01 | Remove FE09 TicketGroupSize | 0.833 | 0.768 | −0.005 | −0.008 | Keep FE09 |
| PR02 | Remove FE05 Title | 0.826 | 0.758 | −0.012 | −0.018 | Keep Title |
| FS03 reference | Remove CB01 Age | 0.837 | 0.774 | −0.001 | −0.002 | Keep CB01 |

*Deltas compare each configuration against the completed forward candidate. The CB01 removal result was already available from FS03, so an additional pruning experiment was unnecessary.*

**Notable findings**

**Title**

Removing FE05 Title caused the largest deterioration, reducing accuracy by 0.012 and F1 by 0.018.

The resulting scores (0.826 / 0.758) matched the raw XGBoost baseline. Although this does not mean the configurations produced identical predictions, it shows that FE09 and CB01 did not improve aggregate cross-validation performance beyond the raw baseline when Title was absent.

Title was therefore retained.

**Age × TicketGroupSize interaction**

FE09 initially improved accuracy by only 0.001 and F1 by 0.002 when added to Title. However, removing FE09 from the completed candidate reduced accuracy by 0.005 and F1 by 0.008.

The available experiments allow us to examine how the contributions of CB01 and FE09 depended on one another:

| CB01 Age | FE09 TicketGroupSize fitted | Accuracy | F1 |
|---|---|---:|---:|
| No | No | 0.836 | 0.772 |
| No | Yes | 0.837 | 0.774 |
| Yes | No | 0.833 | 0.768 |
| **Yes** | **Yes** | **0.838** | **0.776** |

*All configurations retain FE05 Title.*

Without CB01, adding FE09 improved accuracy by 0.001 and F1 by 0.002. With CB01, the same addition improved accuracy by 0.005 and F1 by 0.008.

The resulting **interaction contrasts were +0.004 accuracy and +0.006 F1**.

CB01 showed the same conditional behavior: it reduced performance when FE09 was absent but improved both metrics when FE09 was present.

These results support a predictive interaction between CB01 and FE09 within the tested configurations. They do not establish the underlying mechanism or guarantee that the interaction will generalize.

Both representations were retained.

**Fitted versus full-context TicketGroupSize**

During FS03, FE09 full-context had remained an alternative because it produced higher F1 than fitted semantics when combined with Title alone.

After CB01 was introduced, the two approaches were compared again:

| FE09 semantics | Accuracy | F1 |
|---|---:|---:|
| **Fitted** | **0.838** | **0.776** |
| Full-context | 0.834 | 0.774 |

Full-context reduced accuracy by 0.004 and F1 by 0.002.

The earlier F1 advantage of full-context FE09 therefore did not persist after Age engineering was added.

**Fitted FE09 was retained**, providing both better measured performance and simpler inductive inference requirements.

No removal or alternative improved the completed forward candidate.

#### Final Selection

| Configuration | Accuracy | F1 |
|---|---:|---:|
| Raw baseline | 0.826 | 0.758 |
| FS baseline — FE05 Title | 0.836 | 0.772 |
| **Final selected candidate** | **0.838** | **0.776** |

**Selected representations**

- **FE05 — Title**
- **FE09 — TicketGroupSize:** Fitted semantics
- **CB01 — Age:** Continuous Age and Age bins
- Remaining raw predictors, except where explicitly modified or replaced

**Rejected or excluded representations:** Cabin FE04, Family CB07, Fare engineering including FE08, FE06 Age imputation, and FE09 full-context.

**Improvement over raw baseline:** +0.012 accuracy / +0.018 F1.

Relative to the Title baseline, the final configuration improved accuracy by 0.002 and F1 by 0.004.

No selected representation was removed during Backward Pruning.

The final candidate uses fitted TicketGroupSize semantics, avoiding the additional prediction-population context required by the full-context alternative.

#### Interpretation

XGBoost showed a selective response to feature engineering. Several representations that had performed well during earlier isolated experiments failed to improve the stronger Title-based configuration.

Four findings stood out:

1. **Title remained the most influential engineered representation.** Removing FE05 from the completed candidate reduced accuracy and F1 to the raw baseline values. Its contribution was considerably larger than the gains from the later additions.

2. **Age and TicketGroupSize had complementary, conditional contributions.** CB01 reduced performance without FE09 but improved both metrics when FE09 was present. Likewise, FE09 became more valuable after CB01 was introduced. Their positive interaction helped justify retaining both despite their small individual forward-selection gains.

3. **A positive marginal gain did not guarantee compatibility with later features.** FE08 FarePerFamilyMember initially preserved accuracy and improved F1 by 0.001. However, additional FS06 experiments showed that retaining FE08 alongside CB01 produced worse results than using CB01 without FE08. This supported excluding FE08 from the final configuration, while preserving the finding that it had been slightly beneficial in the earlier context.

4. **Inference semantics affected both performance and practicality.** FE09 full-context initially offered higher F1 with Title alone, but fitted FE09 outperformed it on both metrics after CB01 was added. The selected configuration therefore achieved better measured performance without full-context inference requirements.

These findings are consistent with the possibility that XGBoost already captures some useful nonlinear relationships and interactions from the original predictors, limiting the additional value of explicit feature engineering. However, the experiments do not directly establish this mechanism.

Overall, XGBoost benefited from **a compact set of complementary representations rather than accumulating every feature with a positive isolated result**.

The final candidate achieved **0.838 accuracy / 0.776 F1**, improving upon the raw baseline while retaining fitted, inductive TicketGroupSize semantics.

The main lesson was the importance of evaluating engineered features in their assembled context: both the positive Age × TicketGroupSize interaction and the unfavorable FE08 × Age combination would be missed by considering only isolated feature contributions.

### Extra Trees — Feature Selection

#### Starting Point

Feature selection began with **FE05 Title**, which had achieved strong results during the earlier feature-engineering experiments.

Although Age engineering also produced competitive results, it had multiple promising representations worth investigating. Choosing one as the starting point could have prematurely excluded the others, while maintaining multiple baselines would have increased the number of configurations to explore.

Title, by contrast, provided a single strong candidate within its domain. It was therefore selected as a common reference, allowing the competing Age representations to be evaluated together during Forward Selection.

| Configuration | Accuracy | F1 |
|---|---:|---:|
| Raw baseline | 0.804 | 0.721 |
| **Starting configuration — FE05 Title** | **0.820** | **0.754** |

Title improved accuracy by **0.016** and F1 by **0.033** over the raw baseline, establishing a stronger reference for subsequent feature selection.

#### Forward Selection

Forward Selection investigated whether Age, Fare, Cabin, Family, and Ticket representations could improve the Title-based configuration.

Unlike models where most additional features were rejected, Extra Trees benefited from several successive additions. However, some gains depended on the representations already present, particularly the fitted versus full-context treatment of TicketGroupSize.

##### Experiment summary

| Stage | Representative test | Accuracy | F1 | Δ Acc. | Δ F1 | Decision |
|---|---|---:|---:|---:|---:|---|
| Baseline | FE05 Title | 0.820 | 0.754 | — | — | Reference |
| FS01 | + CB02 Age | 0.822 | 0.756 | +0.002 | +0.002 | Carry |
| FS02 | + CB09 Fare fitted | 0.826 | 0.763 | +0.004 | +0.007 | Carry |
| FS03 | + FE02 HasCabin | 0.819 | 0.752 | −0.007 | −0.011 | Reject |
| FS04 | + CB07 Family | 0.826 | 0.763 | 0.000 | 0.000 | Carry provisionally |
| FS05 | + FE09 TicketGroupSize full-context, with CB09 full-context | **0.829** | **0.766** | +0.003 | +0.003 | Carry |

*Deltas compare each experiment against the configuration carried into its stage. FS03 and FS04 use the FS02 fitted-Fare candidate as their reference. FS05 compares against the FS04 candidate, but also changes CB09 from fitted to full-context semantics; its delta therefore represents the combined configuration change, not the isolated effect of FE09.*

##### Notable decisions

**Age — FS01**

Two Age representations were tested alongside Title:

| Configuration | Accuracy | F1 |
|---|---:|---:|
| Title baseline | 0.820 | 0.754 |
| + CB02 — Title-imputed Age and bins | **0.822** | **0.756** |
| + CB03 — Title + Pclass-imputed Age and bins | **0.822** | **0.756** |

Both improved accuracy and F1 by 0.002.

Since their results were effectively tied, **CB02 was selected** based on its stronger performance in earlier isolated experiments and its simpler imputation strategy.

CB03 remained an alternative, but there was insufficient evidence to justify replacing CB02.

**Fare — FS02**

CB09 introduced Fare-per-family and Fare-per-ticket representations, with TicketGroupSize calculated using either fitted or full-context semantics.

| Configuration | Accuracy | F1 |
|---|---:|---:|
| FS01 — Title + CB02 Age | 0.822 | 0.756 |
| + CB09 fitted | **0.826** | **0.763** |
| + CB09 full-context | 0.823 | 0.758 |

The fitted variant improved accuracy by 0.004 and F1 by 0.007, outperforming the full-context alternative on both metrics.

**CB09 fitted was carried forward.** Its improvement was substantial relative to the small gains observed in FS01, and it did not require full prediction-population context.

The full-context variant remained relevant for later comparison because subsequent Ticket experiments could change how these representations interacted.

**Cabin — FS03**

Two Cabin representations were added to the Title + CB02 Age + CB09 Fare fitted configuration.

| Configuration | Accuracy | F1 |
|---|---:|---:|
| FS02 reference | **0.826** | **0.763** |
| + FE02 HasCabin | 0.819 | 0.752 |
| + FE04 Cabin features | 0.817 | 0.750 |

Both reduced performance. FE02 lowered accuracy by 0.007 and F1 by 0.011, while FE04 produced larger reductions of 0.009 and 0.013.

Neither representation provided useful complementary information in the tested configuration.

**Both Cabin alternatives were rejected.**

**Family — FS04**

Family engineering was tested using FE01 and CB07.

| Configuration | Accuracy | F1 |
|---|---:|---:|
| FS02 reference | **0.826** | **0.763** |
| + FE01 Family | 0.826 | 0.761 |
| + CB07 Family | **0.826** | **0.763** |

FE01 preserved accuracy but reduced F1 by 0.002.

CB07 preserved both metrics, producing a neutral result.

Although CB07 offered no immediate improvement, **it was provisionally retained** to investigate whether Family representations could complement TicketGroupSize during FS05.

This was an exploratory decision rather than evidence that CB07 was already beneficial. Its usefulness would need to be reassessed after Ticket engineering was introduced.

**Ticket — FS05**

FE09 TicketGroupSize was introduced into the configuration containing Title, CB02 Age, CB09 Fare, and CB07 Family.

Two alternatives were tested:

- Fitted CB09 Fare + fitted FE09 TicketGroupSize.
- Full-context CB09 Fare + full-context FE09 TicketGroupSize.

| Configuration | Accuracy | F1 |
|---|---:|---:|
| FS04 reference — fitted CB09, no FE09 | 0.826 | 0.763 |
| + FE09 fitted, retaining CB09 fitted | 0.824 | 0.760 |
| **+ FE09 full-context, with CB09 full-context** | **0.829** | **0.766** |

The fitted combination reduced accuracy by 0.002 and F1 by 0.003.

In contrast, the full-context combination improved both metrics by 0.003, producing the strongest forward-selection result.

An important distinction is that the full-context experiment changed **two aspects of the configuration simultaneously**: the TicketGroupSize semantics used within CB09 Fare and the newly exposed FE09 TicketGroupSize representation.

Therefore, the improvement cannot be attributed exclusively to FE09 or to full-context semantics independently.

This was also a reversal of the earlier FS02 result, where fitted CB09 had outperformed full-context CB09 without FE09.

The findings suggest that the usefulness of TicketGroupSize representations depended on the surrounding features and their construction semantics.

**The full-context combination was selected for Backward Pruning**, while recognizing its additional inference-context requirements.

##### Forward Selection result

The completed candidate contained:

- **FE05 — Title**
- **CB02 — Age:** Title-based imputation and Age bins
- **CB09 — Fare:** Fare-per-family and Fare-per-ticket, full-context semantics
- **CB07 — Family**
- **FE09 — TicketGroupSize:** Full-context semantics
- Remaining raw predictors, except where explicitly modified or replaced

| Configuration | Accuracy | F1 |
|---|---:|---:|
| Starting configuration — FE05 Title | 0.820 | 0.754 |
| **Completed forward candidate — FS05** | **0.829** | **0.766** |

Forward Selection improved accuracy by **0.009** and F1 by **0.012** over the Title baseline.

The most important improvements came from CB09 Fare fitted during FS02 and the later full-context Fare + Ticket combination during FS05.

However, CB07 Family had been retained without an observed improvement, and FS05 introduced additional representations whose individual contributions had not been isolated.

Backward Pruning would therefore investigate whether these features remained necessary and whether a simpler or better-performing combination could be obtained.

#### Backward Pruning

Backward Pruning evaluated whether the representations retained during Forward Selection remained useful in the assembled configuration.

The starting candidate contained FE05 Title, CB02 Age, CB09 Fare full-context, CB07 Family, and FE09 TicketGroupSize full-context, achieving **0.829 accuracy / 0.766 F1**.

The initial removal tests identified several redundant or important representations. Subsequent experiments investigated whether replacing Fare with Family could produce a better configuration and whether TicketGroupSize could be removed to avoid full-context inference requirements.

##### Experiment summary

| Stage | Representative test | Accuracy | F1 | Δ Acc. | Δ F1 | Decision |
|---|---|---:|---:|---:|---:|---|
| FS05 reference | Forward candidate | **0.829** | **0.766** | — | — | Reference |
| PR01 | Remove CB07 Family | 0.829 | 0.766 | 0.000 | 0.000 | Family not necessary with Fare |
| PR02 | Remove FE05 Title | 0.818 | 0.745 | −0.011 | −0.021 | Keep Title |
| PR03 | Remove FE09 TicketGroupSize | 0.829 | 0.766 | 0.000 | 0.000 | No measured contribution in this configuration |
| PR04 | Remove CB02 Age | 0.823 | 0.757 | −0.006 | −0.009 | Keep Age |
| PR05 | Remove CB09 Fare and CB07 Family | 0.828 | 0.765 | −0.001 | −0.001 | Fare nearly redundant |
| PR06 | Remove CB09 Fare, retain CB07 Family | **0.831** | **0.767** | **+0.002** | **+0.001** | Select |
| PR07 | Remove FE09 TicketGroupSize from PR06 | 0.828 | 0.765 | −0.003 | −0.002 | Retain as inductive alternative |

*PR01–PR06 are compared against the FS05 forward candidate. PR07 is compared against PR06, since it tests removing TicketGroupSize from the improved configuration. The reported deltas for PR06 reflect the replacement configuration relative to FS05.*

##### Notable findings

**Family and Fare — PR01, PR05, PR06**

The pruning experiments suggested that CB07 Family's contribution depended on whether CB09 Fare was present.

PR01 removed CB07 Family while retaining Fare, leaving both metrics unchanged at 0.829 accuracy / 0.766 F1.

PR05 removed both Fare and Family, producing a small decline to 0.828 / 0.765.

PR06 then restored CB07 Family without reintroducing Fare, improving performance to 0.831 / 0.767.

Compared with PR05, retaining Family improved accuracy by 0.003 and F1 by 0.002. Compared with FS05, the Fare-free configuration with Family improved accuracy by 0.002 and F1 by 0.001.

| Configuration | Accuracy | F1 |
|---|---:|---:|
| FS05 — Fare + Family + TicketGroupSize | 0.829 | 0.766 |
| PR01 — Fare + TicketGroupSize, without Family | 0.829 | 0.766 |
| PR05 — TicketGroupSize, without Fare or Family | 0.828 | 0.765 |
| **PR06 — Family + TicketGroupSize, without Fare** | **0.831** | **0.767** |

*All four configurations retain FE05 Title and CB02 Age, with full-context TicketGroupSize semantics where applicable.*

These results suggest that Fare and Family provided partly overlapping or conditionally useful information. Family had no measurable contribution while Fare was present, but became beneficial after Fare was removed.

The experiments do not establish the underlying mechanism, and the improvements are small. Nevertheless, PR06 was selected because it achieved the highest measured accuracy and F1 among the tested configurations.

**Title — PR02**

Removing FE05 Title reduced accuracy by 0.011 and F1 by 0.021.

This was the largest deterioration observed during Extra Trees' pruning experiments, supporting Title's continued inclusion as an explicit predictor.

CB02 Age remained in the configuration and used Title indirectly for its imputation, so removing FE05 did not eliminate every use of Title information.

**Age — PR04**

Removing CB02 Age reduced accuracy by 0.006 and F1 by 0.009.

Unlike Family or Fare, the Age representation retained a clear positive contribution in the assembled forward candidate.

CB02 was therefore retained.

**TicketGroupSize — PR03 and PR07**

PR03 initially showed that removing FE09 TicketGroupSize produced no change in accuracy or F1 while CB09 Fare full-context remained present.

However, CB09 itself uses TicketGroupSize-related information to construct Fare-per-ticket representations. Consequently, removing FE09 as an explicit predictor did not eliminate all TicketGroupSize information from the configuration.

After Fare was removed and Family retained in PR06, TicketGroupSize was tested again in PR07:

| Configuration | Accuracy | F1 |
|---|---:|---:|
| **PR06 — Title + Age + Family + FE09 full-context** | **0.831** | **0.767** |
| PR07 — Title + Age + Family, without FE09 | 0.828 | 0.765 |

Removing FE09 now reduced accuracy by 0.003 and F1 by 0.002.

This suggests that FE09 became more useful after the Fare representation was removed. Unlike PR03, PR07 also removed the remaining full-context TicketGroupSize requirement from the tested engineered representations.

**PR06 was retained as the performance-oriented candidate**, while PR07 remained a competitive alternative with simpler inductive inference requirements.

##### Backward Pruning result

The completed pruning phase selected:

- **FE05 — Title**
- **CB02 — Age:** Title-based imputation and Age bins
- **CB07 — Family**
- **FE09 — TicketGroupSize:** Full-context semantics
- Remaining raw predictors, except where explicitly modified or replaced

CB09 Fare was excluded, despite its positive contribution during Forward Selection.

| Configuration | Accuracy | F1 |
|---|---:|---:|
| Forward candidate — FS05 | 0.829 | 0.766 |
| **Selected candidate — PR06** | **0.831** | **0.767** |
| Inductive alternative — PR07 | 0.828 | 0.765 |

Backward Pruning improved the forward candidate by **0.002 accuracy and 0.001 F1**.

The main finding was that a representation useful during Forward Selection was not necessarily part of the best final combination. CB09 Fare had initially provided a meaningful improvement, but replacing it with CB07 Family produced a stronger candidate.

The comparison between PR03 and PR07 also demonstrated that the apparent usefulness of FE09 TicketGroupSize depended on whether TicketGroupSize information remained available indirectly through Fare engineering.

The final choice between PR06 and PR07 therefore involves a modest measured performance advantage for full-context inference versus the simpler inductive requirements of the alternative.

#### Final Selection

Backward Pruning selected **PR06**, which retained FE05 Title, CB02 Age, CB07 Family, and FE09 TicketGroupSize full-context while excluding CB09 Fare.

| Configuration | Accuracy | F1 |
|---|---:|---:|
| Raw baseline | 0.804 | 0.721 |
| FS baseline — FE05 Title | 0.820 | 0.754 |
| Forward candidate — FS05 | 0.829 | 0.766 |
| **Final selected candidate — PR06** | **0.831** | **0.767** |
| Inductive alternative — PR07 | 0.828 | 0.765 |

**Selected representations**

- **FE05 — Title**
- **CB02 — Age:** Title-based imputation and Age bins
- **CB07 — Family**
- **FE09 — TicketGroupSize:** Full-context semantics
- Remaining raw predictors, except where explicitly modified or replaced

**Rejected or excluded representations:** CB03 Age alternative, CB09 Fare, FE02/FE04 Cabin, FE01 Family, and FE09 fitted.

**Improvement over raw baseline:** +0.027 accuracy / +0.046 F1.

Relative to the Title baseline, the selected configuration improved accuracy by 0.011 and F1 by 0.013. Backward Pruning contributed a further 0.002 accuracy and 0.001 F1 over the completed forward candidate.

**Alternative — PR07**

PR07 retained Title, CB02 Age, and CB07 Family while removing FE09 TicketGroupSize.

It achieved **0.828 accuracy / 0.765 F1**, only 0.003 accuracy and 0.002 F1 below PR06.

PR07 is therefore a competitive **inductive alternative** that avoids the prediction-population context required by FE09 full-context. PR06 remains the performance-oriented selection, but PR07 may be preferable when simpler inference requirements are more important than the small observed performance difference.

#### Interpretation

Extra Trees benefited from combining several engineered representations, but their contributions were not independent. Forward Selection identified promising additions, while Backward Pruning showed that the best combination differed from the strongest accumulated forward candidate.

Four findings stood out:

1. **Title and Age remained important throughout selection.** FE05 Title provided a strong starting point, and CB02 Age improved it further. Removing either representation during pruning reduced performance, supporting their inclusion in the final configuration.

2. **Family became beneficial after Fare was removed.** CB07 Family was neutral during FS04 and unnecessary while CB09 Fare remained present in PR01. However, after removing Fare, retaining Family improved accuracy by 0.003 and F1 by 0.002 relative to PR05. This suggests that the representations offered overlapping or conditionally useful information, with Family providing the stronger combination in the final candidate.

3. **TicketGroupSize's contribution depended on the surrounding representations.** During PR03, removing FE09 had no measurable effect while CB09 Fare full-context remained available, potentially preserving TicketGroupSize information indirectly. After Fare was removed, PR07 showed a decline when FE09 was excluded. This supports retaining TicketGroupSize in the final full-context configuration.

4. **The strongest measured configuration was not necessarily the simplest to deploy.** PR06 achieved the highest accuracy and F1 but required full prediction-population context for FE09. PR07 sacrificed only a small amount of measured performance while supporting inductive inference, making it a meaningful alternative rather than a discarded configuration.

These findings are consistent with the possibility that some engineered representations supplied redundant information or altered how Extra Trees partitioned the feature space. However, the experiments do not establish the underlying mechanism.

The performance differences were measured through cross-validation used during feature selection. Small improvements, particularly the advantage of PR06 over PR07, should therefore be treated as exploratory rather than independent evidence of better generalization.

Overall, Extra Trees benefited from **selecting complementary representations rather than retaining every feature that improved performance during Forward Selection**.

The final candidate achieved **0.831 accuracy / 0.767 F1**, improving upon the raw baseline while preserving a competitive inductive alternative.

The main lesson was that Backward Pruning can reveal better feature combinations than Forward Selection alone. In this case, removing a previously beneficial Fare representation and retaining Family produced the strongest measured result.

### Decision Tree — Feature Selection

#### Starting Point

Decision Tree started from a raw baseline of **0.803 accuracy / 0.702 F1**.

FE05 Title improved performance to **0.823 accuracy / 0.756 F1**, representing gains of +0.020 accuracy and +0.054 F1 over the raw baseline.

Title was therefore selected as the starting configuration for Forward Selection. Its substantial improvement, particularly in F1, provided a stronger reference for evaluating additional representations.

| Configuration | Accuracy | F1 |
|---|---:|---:|
| Raw baseline | 0.803 | 0.702 |
| **FS baseline — FE05 Title** | **0.823** | **0.756** |
| Improvement | +0.020 | +0.054 |

#### Forward Selection

Starting from FE05 Title, Forward Selection evaluated Fare, Age, Family, Ticket, and Cabin representations sequentially.

| Stage | Representative experiment | Accuracy | F1 | Δ Accuracy | Δ F1 | Decision |
|---|---|---:|---:|---:|---:|---|
| Baseline | FE05 Title | 0.823 | 0.756 | — | — | Starting point |
| FS01 | CB06 Fare — full-context | 0.827 | 0.763 | +0.004 | +0.007 | Retain |
| FS02 | CB02 Age — Title imputation + bins | 0.826 | 0.757 | −0.001 | −0.006 | Reject |
| FS03 | CB07 Family | 0.827 | 0.763 | 0.000 | 0.000 | Retain provisionally |
| FS04 | FE09 TicketGroupSize — full-context | 0.826 | 0.764 | −0.001 | +0.001 | Retain provisionally |
| FS05 | FE04 Cabin features | 0.826 | 0.764 | 0.000 | 0.000 | Retain provisionally |

*Deltas compare each experiment against the configuration carried into its stage. FS02's rejected Age representation was not included in FS03 or later stages.*

**FS01 — Fare**

Three CB06 Fare representations were tested:

| Representation | Δ Accuracy | Δ F1 |
|---|---:|---:|
| CB06 fitted | −0.003 | +0.005 |
| CB06 batch | −0.003 | +0.004 |
| **CB06 full-context** | **+0.004** | **+0.007** |

Only the full-context representation improved both metrics, reaching **0.827 accuracy / 0.763 F1**.

CB06 full-context was selected and carried forward. Its improvement suggested that Decision Tree could benefit from the additional Fare representations, although the observed advantage depended on the preprocessing semantics.

**FS02 — Age**

Three Age alternatives were evaluated on top of Title and CB06 Fare full-context:

| Representation | Δ Accuracy | Δ F1 |
|---|---:|---:|
| FE11 — Age bins | −0.008 | −0.010 |
| FE06 — Title-based Age imputation | −0.001 | −0.006 |
| CB02 — Title-based imputation + bins | −0.001 | −0.006 |

All three reduced performance relative to FS01.

Neither Age binning nor Title-based imputation provided an improvement in this configuration. No Age patch was carried forward, and FS03 continued from the Title + CB06 Fare candidate.

**FS03 — Family**

CB07 Family and FE01 Family were both tested, producing identical results: **0.827 accuracy / 0.763 F1**, with no change from FS01.

CB07 was retained provisionally because it provided a broader set of Family representations that could potentially interact with later features.

This was an exploratory decision rather than evidence that the additional Family features were already beneficial.

**FS04 — Ticket**

FE09 TicketGroupSize was evaluated using three preprocessing semantics.

| Configuration | Δ Accuracy | Δ F1 |
|---|---:|---:|
| FE09 fitted + CB06 fitted | −0.014 | −0.009 |
| FE09 batch + CB06 batch | −0.014 | −0.010 |
| **FE09 full-context + CB06 full-context** | **−0.001** | **+0.001** |

The full-context configuration reached **0.826 accuracy / 0.764 F1**, representing a small accuracy decrease and F1 improvement relative to FS03.

The fitted and batch alternatives performed substantially worse. However, these configurations also changed CB06 Fare's preprocessing semantics, so their differences cannot be attributed solely to TicketGroupSize.

FE09 full-context was retained provisionally to investigate possible interactions with Cabin, but its limited contribution made it a priority for Backward Pruning.

**FS05 — Cabin**

Two Cabin representations were tested on top of Title, CB06 Fare, CB07 Family, and FE09 TicketGroupSize:

| Representation | Δ Accuracy | Δ F1 |
|---|---:|---:|
| FE04 — Cabin features | 0.000 | 0.000 |
| FE02 — HasCabin | 0.000 | 0.000 |

Neither representation changed performance relative to FS04.

FE04 was carried into Backward Pruning provisionally, while FE02 remained an alternative for subsequent testing.

As with Family, retaining Cabin was exploratory: the objective was to determine whether it contributed useful interactions or could be simplified during pruning.

**Forward Selection outcome**

The completed forward candidate combined:

- FE05 — Title
- CB06 — Fare features, full-context
- CB07 — Family features
- FE09 — TicketGroupSize, full-context
- FE04 — Cabin features
- Remaining raw predictors, except where explicitly modified or replaced

It achieved **0.826 accuracy / 0.764 F1**, improving upon the Title baseline by +0.003 accuracy and +0.008 F1.

Although CB06 Fare produced the clearest improvement, several subsequent additions were neutral or mixed. Consequently, the forward candidate contained representations whose individual contributions had not been established.

Backward Pruning would therefore focus on identifying which representations were necessary, whether simpler alternatives performed as well or better, and whether the full-context dependency could be eliminated without sacrificing performance.

---

#### Backward Pruning

Backward Pruning started from the completed Forward Selection candidate:

**FE05 Title + CB06 Fare full-context + CB07 Family + FE09 TicketGroupSize full-context + FE04 Cabin**, achieving **0.826 accuracy / 0.764 F1**.

The initial objective was to remove unnecessary representations while preserving performance. However, early experiments revealed that Fare and Cabin might provide partly overlapping information, leading to the investigation of two alternative configurations.

Consequently, **PR01–PR03 explored competing feature combinations**, while **PR04–PR05 returned to targeted pruning** after selecting a promising inductive candidate.

| Stage | Representative experiment | Accuracy | F1 | Δ Accuracy | Δ F1 | Decision |
|---|---|---:|---:|---:|---:|---|
| FS05 | Forward candidate | 0.826 | 0.764 | — | — | Reference |
| PR01 | Remove CB06 Fare, retain FE04 | 0.827 | 0.763 | +0.001 | −0.001 | Explore both branches |
| PR02 | Remove FE05 Title | 0.809 | 0.735 | −0.017 | −0.029 | Retain Title |
| PR03 | Remove CB06 + FE09, use FE02 | 0.827 | 0.765 | +0.001 | +0.001 | Select new candidate |
| PR04 | Remove CB07 Family from PR03 candidate | 0.826 | 0.760 | −0.001 | −0.005 | Retain Family |
| PR05 | Remove FE02 HasCabin from PR03 candidate | 0.824 | 0.761 | −0.003 | −0.004 | Retain Cabin |

*PR01–PR03 are compared against FS05. PR04–PR05 are compared against the selected PR03 configuration, Title + Family CB07 + Cabin FE02.*

**PR01 — Fare and Cabin: Two Competing Branches**

Removing CB06 Fare while retaining FE04 Cabin produced **0.827 accuracy / 0.763 F1**, nearly matching the original candidate.

However, removing both Fare and Cabin reduced performance to **0.820 / 0.757**.

| Configuration | Accuracy | F1 |
|---|---:|---:|
| Title + Fare CB06 + Family + Ticket + Cabin FE04 | 0.826 | 0.764 |
| Title + Fare CB06 + Family + Ticket, without Cabin | 0.826 | 0.764 |
| Title + Family + Ticket + Cabin FE04, without Fare | 0.827 | 0.763 |
| Title + Family + Ticket, without Fare or Cabin | 0.820 | 0.757 |

These comparisons revealed a conditional relationship:

- With Fare present, removing Cabin did not change either metric.
- With Cabin present, removing Fare produced a small accuracy gain and F1 decline.
- Without Cabin, removing Fare reduced accuracy by 0.006 and F1 by 0.007.

This suggested that CB06 Fare and FE04 Cabin provided partly substitutable information in the tested configurations.

However, the differences were small, and neither branch was clearly superior.

Rather than immediately discarding Fare, **both the Fare-based and Cabin-based branches were retained for further investigation**, particularly to determine whether subsequent feature removals would favor one.

**PR02 — Title: Testing Its Importance Across Branches**

PR02 removed FE05 Title from multiple configurations, both to measure its contribution and to investigate whether its absence would clarify the choice between Fare and Cabin.

| Configuration without Title | Accuracy | F1 |
|---|---:|---:|
| Fare CB06 + Family + Ticket + Cabin FE04 | 0.809 | 0.735 |
| Fare CB06 + Family + Ticket | 0.809 | 0.735 |
| Family + Ticket + Cabin FE04 | 0.806 | 0.715 |

All configurations suffered substantial declines compared with their Title-containing counterparts.

Removing Title from FS05 reduced accuracy by 0.017 and F1 by 0.029. Removing Title alongside Fare caused an even larger decline of 0.020 accuracy and 0.049 F1.

Although the Fare-based configuration performed better than the Cabin-only configuration without Title, the difference was not compelling enough to favor either branch. Neither configuration performed sufficiently well to justify removing Title.

Therefore, **PR02 confirmed that Title should be retained but did not resolve the Fare-versus-Cabin decision**.

Both branches remained under consideration.

**PR03 — Ticket Removal and the FE02 Discovery**

PR03 continued investigating the competing branches while removing FE09 TicketGroupSize.

The corrected experiments using FE04 Cabin produced:

| Configuration | Accuracy | F1 | Full-context required |
|---|---:|---:|---|
| Title + Fare CB06 + Family + Cabin FE04 | 0.825 | 0.761 | Yes |
| Title + Family + Cabin FE04 | 0.827 | 0.763 | No |
| Title + Fare CB06 + Family | 0.827 | 0.763 | Yes |

Removing TicketGroupSize did not reveal a clear performance winner between the Fare and Cabin branches.

Both leading configurations achieved **0.827 accuracy / 0.763 F1**. However, the Cabin-based configuration no longer required full-context preprocessing, whereas CB06 Fare continued using TicketGroupSize information indirectly.

This made the Cabin branch more attractive from an inference and deployment perspective, even before considering further improvements.

**Accidental FE02 substitution**

During the initial PR03 experiments, FE02 HasCabin was accidentally used instead of FE04 Cabin features.

After identifying and correcting the mistake, the original FE02 results were preserved and compared against the intended FE04 configurations.

| Configuration | FE04 Accuracy | FE04 F1 | FE02 Accuracy | FE02 F1 |
|---|---:|---:|---:|---:|
| Title + Fare CB06 + Family, without FE09 | 0.825 | 0.761 | 0.826 | 0.762 |
| Title + Family, without Fare or FE09 | 0.827 | 0.763 | 0.827 | **0.765** |

The accidental substitution revealed that FE02 performed slightly better than FE04 in both tested combinations. Although the leading accuracy remained unchanged, FE02's combination of higher F1, simpler Cabin engineering, and independence from full-context preprocessing favored its selection as the main candidate for further pruning.

Therefore, the new candidate selected for further pruning was:

**FE05 Title + CB07 Family + FE02 HasCabin — 0.827 accuracy / 0.765 F1.**

**PR04 — Family**

With the new candidate established, PR04 returned to targeted feature removal, testing whether CB07 Family remained beneficial.

Both Cabin representations were examined to verify that the result did not depend solely on the choice of FE02.

| Configuration | Accuracy | F1 |
|---|---:|---:|
| Title + Family CB07 + Cabin FE04 | 0.827 | 0.763 |
| Title + Cabin FE04 | 0.826 | 0.758 |
| **Title + Family CB07 + Cabin FE02** | **0.827** | **0.765** |
| Title + Cabin FE02 | 0.826 | 0.760 |

Removing Family reduced accuracy by 0.001 and F1 by 0.005 with either Cabin representation.

This was notable because CB07 Family had been neutral during Forward Selection while CB06 Fare was present.

The results suggested that **Family became more useful after Fare and TicketGroupSize were removed**, providing further evidence of conditional feature contributions.

FE02 also retained its 0.002 F1 advantage over FE04 in both the Family-containing and Family-removed configurations.

CB07 Family was therefore retained.

**PR05 — HasCabin**

Finally, PR05 removed FE02 HasCabin from the selected candidate while retaining FE05 Title and CB07 Family.

| Configuration | Accuracy | F1 |
|---|---:|---:|
| **Title + Family CB07 + Cabin FE02** | **0.827** | **0.765** |
| Title + Family CB07 | 0.824 | 0.761 |
| **Difference** | **−0.003** | **−0.004** |

Removing HasCabin reduced both metrics.

Although the decline was modest, it supported retaining FE02 alongside Title and Family.

Together, PR04 and PR05 showed that both CB07 Family and FE02 HasCabin contributed positively to the selected reduced configuration under the tested conditions.

No further feature removal was supported by the available results.

**Pruning Outcome**

The pruning phase revealed several important relationships:

| Feature or relationship | Observation | Interpretation |
|---|---|---|
| FE05 Title | Removing Title caused substantial declines | Consistently valuable |
| CB06 Fare ↔ Cabin | Cabin became beneficial after Fare removal | Possible conditional redundancy |
| CB07 Family | Neutral with Fare, beneficial in the reduced Cabin branch | Conditional contribution |
| FE09 TicketGroupSize | Competitive configurations remained after its removal | Not necessary for the selected candidate |
| FE02 vs FE04 Cabin | FE02 produced slightly higher F1 in the tested reduced configurations | Simpler representation preferred |
| Full-context engineering | Inductive Cabin branch matched or exceeded the leading Fare branch | Full-context dependency unnecessary for the selected candidate |

These findings describe observed relationships between cross-validation results, not proven causal mechanisms. Small differences may depend on the training folds, model randomness, or the particular configurations evaluated.

**Selected candidate:** FE05 Title + CB07 Family + FE02 HasCabin.

**Performance:** 0.827 accuracy / 0.765 F1.

Backward Pruning therefore accomplished more than removing unnecessary features. It identified conditional relationships between engineered representations and uncovered a simpler, inductive configuration that slightly outperformed the original forward candidate in both metrics.

#### Final Selection

Backward Pruning selected **FE05 Title + CB07 Family + FE02 HasCabin**, excluding the additional Age, Fare, and Ticket engineering explored during Forward Selection.

The selected configuration achieved **0.827 accuracy / 0.765 F1**, matching the highest accuracy among the leading candidates while achieving a slightly higher F1.

| Configuration | Accuracy | F1 |
|---|---:|---:|
| Raw baseline | 0.803 | 0.702 |
| FS baseline — FE05 Title | 0.823 | 0.756 |
| Forward candidate — FS05 | 0.826 | 0.764 |
| Alternative — FE05 Title + CB06 Fare full-context | 0.827 | 0.763 |
| **Final selected candidate — PR03 (FE02)** | **0.827** | **0.765** |

**Selected representations**

- **FE05 — Title:** Extracts passenger titles as an additional predictor.
- **CB07 — Family:** Retains SibSp/Parch and adds FamilySize/IsAlone.
- **FE02 — HasCabin:** Indicates whether Cabin information is available.
- Remaining raw predictors, except where explicitly modified or replaced.

**Excluded representations:** CB06 Fare, FE09 TicketGroupSize, FE04 Cabin, and the tested Age alternatives.

**Improvement over raw baseline:** +0.024 accuracy / +0.063 F1.

Relative to the Title baseline, the final configuration improved accuracy by 0.004 and F1 by 0.009. Compared with the completed forward candidate, it improved accuracy by 0.001 and F1 by 0.001.

**Competitive alternative — Title + CB06 Fare full-context**

The Fare-based alternative achieved **0.827 accuracy / 0.763 F1**, matching the final configuration's accuracy while trailing by 0.002 F1.

Both configurations remained competitive, but the selected candidate offered several advantages:

- Slightly higher measured F1 at equal accuracy.
- Fewer engineered representations than the completed forward candidate.
- No dependency on full prediction-population context.
- Targeted pruning comparisons supporting the retention of Title, Family, and HasCabin.

The Fare-based alternative remains worth documenting because later hyperparameter tuning may change the relative performance of these feature sets.

#### Interpretation

Decision Tree benefited from feature engineering, but the experiments showed that **the usefulness of individual representations depended strongly on which other features were present**.

Five findings stood out:

1. **Title was the most consistently valuable engineered representation.** Adding FE05 Title improved the raw baseline substantially, particularly in F1. Removing it during pruning caused large declines across multiple configurations, supporting its retention regardless of whether Fare or Cabin was used.

2. **Fare and Cabin showed evidence of conditional redundancy.** CB06 Fare full-context initially improved performance, while FE04 Cabin was neutral when added during Forward Selection. However, after Fare was removed, Cabin became beneficial. This suggested that the representations provided partly overlapping information, although the experiments did not establish the underlying mechanism.

3. **Family became useful in the reduced Cabin configuration.** CB07 Family was neutral during Forward Selection with Fare present. After Fare and TicketGroupSize were removed, removing Family reduced accuracy by 0.001 and F1 by 0.005. This demonstrated why a neutral feature should not automatically be discarded without considering its contribution in other combinations.

4. **The simpler Cabin representation performed slightly better.** FE02 HasCabin achieved higher F1 than FE04 in the tested reduced configurations, without sacrificing accuracy in the leading inductive branch. Its selection also illustrates the value of investigating unexpected experimental results: an accidental substitution revealed a promising alternative that was subsequently compared and retained.

5. **Full-context engineering was not necessary for the selected configuration.** Removing CB06 Fare and FE09 TicketGroupSize eliminated the need for prediction-population context. The resulting inductive configuration matched the leading Fare-based alternative in accuracy while slightly improving F1, making it preferable for simpler and more predictable inference.

These results support conditional relationships between engineered representations, but do not establish which decision rules produced them. The small differences among the leading configurations remain exploratory.

Overall, Decision Tree benefited most consistently from **Title engineering**, while the final improvements came from identifying a complementary combination of Family and Cabin representations.

The selected configuration achieved **0.827 accuracy / 0.765 F1**, improving upon the raw baseline while avoiding full-context dependencies.

The main lesson was that **Backward Pruning can reveal useful feature combinations that Forward Selection alone would overlook**. In this case, exploring alternative branches and revisiting a seemingly neutral Cabin representation produced a simpler, competitive inductive configuration.

### Cross-Model Findings and Lessons Learned

Feature Selection revealed that the value of engineered features depended not only on the information they represented, but also on the model, the surrounding feature configuration, and the preprocessing approach used to construct them.

Across the seven models, the strongest results did not consistently come from adding more engineered features. Some models benefited from combining complementary representations, while others improved after removing features or replacing previously selected combinations.

The experiments also demonstrated the importance of investigating feature interactions, preserving competitive alternatives, and distinguishing predictive performance from practical inference requirements.

#### Cross-Model Findings

**1. Title was the most consistently valuable engineered feature**

FE05 Title provided substantial improvements over the raw baseline for every model during the earlier feature-engineering experiments, making it a useful starting point for Feature Selection.

It remained an explicit predictor in six of the seven selected configurations.

Random Forest was the exception: its accuracy-oriented candidate removed Title as a separate input. However, Title remained involved indirectly through CB03's Age imputation.

Title's contribution was also repeatedly confirmed during Backward Pruning. Removing it produced some of the largest performance declines for Logistic Regression, SVC, KNN, XGBoost, and Decision Tree.

This made Title the most consistently useful engineered representation investigated, although its measured contribution varied by model and feature configuration.

**2. Feature contributions were conditional on the surrounding representations**

One of the clearest recurring findings was that a feature's contribution could change substantially depending on which other representations were present.

Several experiments illustrated this:

| Model | Conditional relationship | Observation |
|---|---|---|
| Logistic Regression | Age CB03 and surrounding features | CB03's contribution became substantially larger after pruning |
| KNN | Deck FE03 × TicketGroupSize FE09 | The combination performed better than the separate additions suggested |
| XGBoost | Age CB01 × TicketGroupSize FE09 | CB01 was detrimental without FE09 but beneficial with it |
| Extra Trees | Family CB07 and Fare CB09 | Family became useful after Fare was removed |
| Decision Tree | Cabin and Fare | Cabin became beneficial after Fare was removed |
| Random Forest | Title, Age CB03, and Fare | The highest-accuracy configuration emerged after removing Title and Fare as explicit predictors |

These findings explain why isolated feature-engineering results were useful for prioritization but insufficient for determining the final feature sets.

They also demonstrate why neutral or slightly detrimental representations sometimes deserved further investigation.

However, these are observed predictive relationships within the tested configurations. They do not necessarily establish direct feature interactions within a model's learned decision function or reveal the underlying mechanism.

**3. Different models favored different representations of the same information**

The seven models did not converge on a common feature set.

Age engineering provides a useful example:

- Logistic Regression and Random Forest selected CB03, using Title and Pclass for Age imputation alongside continuous Age and Age bins.
- SVC and Extra Trees selected CB02, using Title-based Age imputation and Age bins.
- XGBoost selected CB01, retaining continuous Age and adding Age bins.
- KNN retained its original Age representation.
- Decision Tree did not retain additional Age engineering in its selected configuration.

Fare and TicketGroupSize showed similar differences.

KNN benefited from both normalized Fare and TicketGroupSize as a separate feature. XGBoost benefited from fitted TicketGroupSize without additional Fare engineering. Logistic Regression improved after removing the Fare domain, while Random Forest's accuracy-oriented candidate also excluded Fare.

These results reinforce that **feature engineering should be evaluated for each model rather than assumed to transfer between algorithms**.

They also suggest that maintaining reusable feature patches is valuable: the same representations can be tested across different models without requiring every model to use them.

**4. More engineered features did not consistently produce better results**

The final configurations differed considerably in complexity.

Logistic Regression achieved its best result after removing engineered Family, TicketGroupSize, and Fare representations from its completed forward candidate.

Random Forest improved accuracy by replacing its Title-based forward candidate with a different, smaller configuration centered on CB03 Age.

Decision Tree identified a reduced Title + Family + HasCabin configuration that matched the leading accuracy of the more complex alternatives while slightly improving F1.

In contrast, KNN retained all four representations assembled during Forward Selection. Their combined contribution was supported by pruning, particularly the relationship between Deck and TicketGroupSize.

The general finding was not that simpler configurations were always better, but that **additional representations needed to justify their contribution within the assembled feature set**.

**5. Backward Pruning served different purposes across models**

Backward Pruning was not simply a procedure for removing unnecessary features.

Its role varied according to what Forward Selection had discovered:

| Model | Main contribution of Backward Pruning |
|---|---|
| Logistic Regression | Removed detrimental or unnecessary representations, improving both metrics |
| SVC | Confirmed that the retained representations remained useful |
| Random Forest | Identified an alternative, accuracy-oriented configuration |
| KNN | Confirmed the assembled feature set and exposed conditional contributions |
| XGBoost | Confirmed the selected representations and quantified the Age × TicketGroupSize relationship |
| Extra Trees | Revealed a better Family-based alternative after removing Fare |
| Decision Tree | Compared competing Fare/Cabin branches and selected a simpler inductive configuration |

This was one of the strongest arguments for using Forward Selection and Backward Pruning together.

Forward Selection identified promising combinations, while Backward Pruning tested whether their apparent contributions survived changes to the surrounding features.

**6. Preprocessing semantics affected both predictive results and inference requirements**

TicketGroupSize-related features were tested using fitted, batch, and full-context approaches.

The distinction mattered because the same conceptual feature could produce different results depending on how TicketGroupSize was calculated.

It also affected how predictions could be generated.

SVC, KNN, and Extra Trees selected configurations requiring full prediction-population context. Logistic Regression, Random Forest, XGBoost, and Decision Tree selected configurations without that dependency.

Importantly, full-context preprocessing was not consistently superior.

XGBoost favored fitted TicketGroupSize after Age engineering was introduced. Extra Trees and Decision Tree preserved competitive inductive alternatives, while SVC's full-context advantage over its raw-Fare alternative was only 0.001 in both metrics.

These findings demonstrated that preprocessing semantics should be treated as part of the experimental configuration rather than an interchangeable implementation detail.

#### Lessons Learned

**1. Look for meaningful information hidden within existing features.**

Title was the most consistently useful engineered representation, improving the initial results across all seven models. Unlike transformations such as FamilySize or Age bins, which reorganized information already available through other predictors, Title extracted meaningful information from the otherwise unused Name field.

This highlighted the value of examining what each variable contains, rather than focusing exclusively on mathematical transformations of existing predictors. Domain knowledge and careful data exploration can reveal useful information that the model's current input representation does not expose.

The experiments do not establish that extracted features are generally superior to transformed ones, but they demonstrate why **making previously inaccessible information available to a model can be an especially valuable feature-engineering strategy**.

**2. Use isolated experiments to guide the search, not dictate the final selection.**

The earlier Feature Investigation results provided an efficient way to prioritize domains and representations. However, several important improvements emerged only after combining or removing features.

Initial rankings were therefore most useful as a search heuristic, not as fixed acceptance rules.

**3. Preserve promising alternatives when the evidence is inconclusive.**

Several decisions benefited from keeping alternative representations available.

Logistic Regression revisited CB02 Age after selecting CB03. Random Forest reconsidered CB03 after rejecting it during Forward Selection. Decision Tree continued exploring Fare and Cabin branches until later experiments provided a more useful comparison.

Prematurely committing to one representation could have hidden these findings.

**4. Investigate neutral features when there is a reasonable interaction hypothesis.**

KNN's Deck representation initially produced a small accuracy gain accompanied by an F1 decline. Retaining it provisionally allowed the later Deck × TicketGroupSize combination to be discovered.

Extra Trees and Decision Tree similarly demonstrated that Family or Cabin representations could become useful after other features were removed.

This does not mean every neutral feature should be retained. Rather, additional experiments are justified when earlier results or a plausible relationship provide a reason to investigate.

**5. Use targeted comparisons to understand unexpected results.**

Some of the most informative experiments came from investigating results that did not follow the expected progression.

Four-way comparisons helped quantify conditional contributions for KNN and XGBoost. Fare-removal experiments clarified Logistic Regression's representation effects. Decision Tree's accidental FE02 substitution revealed a competitive alternative worth testing systematically.

These investigations made the conclusions more informative than simply selecting the configuration with the highest score.

**6. Balance predictive performance with complexity and inference practicality.**

Small cross-validation differences did not always justify additional preprocessing requirements.

Where configurations performed similarly, representation simplicity and inductive inference could provide reasonable selection criteria.

This was particularly relevant to SVC, Extra Trees, and Decision Tree, where competitive alternatives differed in their dependency on full prediction context.

**7. Treat selected configurations as candidates for further validation.**

The leaderboard represents configurations chosen using the same cross-validation evidence that guided Feature Selection.

Consequently, the recorded improvements should not be interpreted as independent estimates of future performance.

Hyperparameter optimization may also change the relative performance of the selected feature sets, especially where differences were small.

Competitive alternatives should therefore remain available for later comparison, and final generalization should be assessed using data not involved in feature selection or tuning.

#### Conclusion

Feature Selection improved the understanding of how each model responded to engineered representations and produced seven model-specific candidates for subsequent optimization.

**Logistic Regression achieved the highest recorded cross-validation accuracy and F1**, reaching 0.841 and 0.787, respectively. However, the broader result was that no single feature-engineering strategy worked best for every model.

The experiments demonstrated that feature contributions were conditional, that preprocessing choices could affect both performance and inference requirements, and that carefully targeted pruning could be as valuable as adding new features.

The most important methodological lesson was to **treat feature selection as an iterative investigation rather than a one-directional search for additional predictors**.

The next stage is hyperparameter optimization, using these selected configurations and their competitive alternatives as starting points for further experimentation.

# Draft

## Hyperparameter and Decision Threshold Optimization

### Objective

Following the Feature Engineering and Feature Selection investigations, this stage aims to further improve each model by investigating its hyperparameters and classification decision rule.

In addition to improving predictive performance, the investigation aims to develop a practical understanding of how different model configurations affect learning, generalization, and classification behavior.

The objective is not necessarily to identify the globally optimal configuration, but to establish a competitive, well-understood, and experimentally justified configuration for each model.

### Investigation methodology

Feature Engineering and Feature Selection were performed using representative base configurations for each model. These configurations provided consistent references against which the effects of feature transformations, additions, and removals could be evaluated.

Hyperparameter Optimization (HPO) builds upon the feature configurations established during those investigations.

Although changing model hyperparameters may also change the usefulness of individual features, jointly investigating every possible combination of features, preprocessing strategies, and model parameters would considerably increase the search space and experimental cost.

Instead, the investigation follows a progressive approach:

1. Establish representative base model configurations.
2. Investigate feature engineering alternatives.
3. Select useful feature combinations through forward selection and backward pruning.
4. Optimize model hyperparameters while retaining the selected feature configuration.
5. Investigate decision thresholds and their interactions with relevant training parameters.

This approach prioritizes controlled comparisons, interpretability, and a manageable experimental scope over exhaustive optimization.

### Hyperparameter Optimization (HPO)

Hyperparameter Optimization investigates parameters that influence how a model learns from its training data.

Depending on the model, these may include regularization strength, regularization type, kernel configuration, tree complexity, ensemble size, learning rate, and class weighting.

The investigation generally follows a broad-to-narrow strategy:

- Identify promising parameter regions through coarse searches.
- Compare relevant configuration alternatives using representative parameter ranges.
- Refine promising configurations where further investigation is justified.
- Investigate interactions between parameters when they are likely to influence the conclusions.
- Retain simpler or established configurations when alternatives offer no compelling improvement.

Where different configuration alternatives require substantially different hyperparameters, broad comparisons should preferably precede detailed refinement. This reduces the risk of investing considerable effort in optimizing an alternative that may subsequently be discarded.

The exact experimental sequence and search space are adapted to the characteristics of each model.

### Decision Threshold Optimization (TH)

Decision Threshold Optimization investigates how model scores are converted into final classification predictions.

Unlike hyperparameter optimization, adjusting a decision threshold does not change the fitted model. Instead, it changes the classification rule applied to its predicted probabilities or decision scores.

This investigation serves two purposes:

- Determine whether an alternative decision threshold improves the primary evaluation metric.
- Understand the precision–recall trade-offs available without modifying the model's learning process.

Where supported by the model, additional exploratory experiments may investigate interactions between class weighting and threshold adjustment.

Class weighting modifies the training objective, whereas threshold adjustment modifies the decision rule. Investigating them together helps determine whether changes introduced during training provide benefits beyond those achievable through threshold adjustment alone.

### Evaluation methodology

Accuracy remains the primary evaluation metric, consistent with the Titanic competition objective.

F1 is used as a secondary metric, while precision, recall, training performance, and variation across validation folds provide additional context.

Hyperparameter experiments use the established five-fold stratified cross-validation configuration without shuffling, maintaining consistent evaluation partitions across comparable experiments.

Decision threshold experiments use nested cross-validation to separate threshold selection from performance evaluation.

For each outer fold:

1. Reserve the outer validation subset for evaluation.
2. Generate out-of-fold prediction scores through inner cross-validation on the outer training subset.
3. Evaluate candidate thresholds using these inner predictions.
4. Select the threshold with the highest accuracy, using F1 and proximity to the default threshold as successive tie-breakers.
5. Refit the model using the complete outer training subset.
6. Evaluate both the default and selected thresholds on the outer validation subset.

This procedure evaluates threshold selection without using the corresponding outer validation observations to select the threshold.

### Configuration selection

The highest observed cross-validation score does not automatically determine the preferred configuration.

Configuration selection also considers:

- Magnitude and consistency of observed improvements.
- Performance across secondary evaluation metrics.
- Training and validation performance differences.
- Model complexity and practical requirements.
- The experimental evidence supporting the configuration.
- Whether further optimization is likely to justify its computational and investigative cost.

Small improvements may reflect validation variability rather than meaningful improvements in generalization. Established configurations may therefore be retained when alternatives demonstrate comparable performance without a compelling advantage.

### Methodological limitations

The progressive investigation does not guarantee that the selected feature and model configurations are globally optimal. Interactions between features, preprocessing strategies, and hyperparameters may remain unexplored.

Repeated experimentation using the same dataset and validation partitions may also introduce selection bias.

Nested cross-validation separates threshold selection from outer-fold evaluation, but it does not eliminate bias introduced by earlier feature and hyperparameter selection.

Similarly, independently optimizing thresholds for several fixed class-weight configurations and subsequently selecting the best configuration using their outer-CV results constitutes exploratory screening rather than an unbiased evaluation of joint optimization.

Where such interactions demonstrate promising improvements, a more rigorous joint selection procedure may be investigated.

The results should therefore be interpreted as comparative experimental evidence supporting configuration decisions, rather than definitive estimates of performance on entirely unseen data.

## Logistic Regression

### Objective

Investigate whether hyperparameter and decision threshold optimization can improve the feature-selected Logistic Regression model, understand how its main parameters affect classification performance, and identify a competitive configuration supported by experimental evidence.

### Starting configuration

The investigation builds upon the feature configuration selected during Feature Selection:

`pr03__removing_fare__logreg`

The feature representation and preprocessing configuration remain fixed throughout the investigation.

The initial model uses:

- Regularization strength: `C=1.0`
- Regularization type: `penalty="l2"`
- Solver: `solver="lbfgs"`
- Class weighting: `class_weight=None`
- Decision threshold: `0.5`

Accuracy remains the primary evaluation metric, with F1 as secondary. Precision, recall, training performance, and variation across validation folds provide additional context.

### HPO01–02 — Regularization strength

**Objective**

Investigate the effect of regularization strength and determine whether an alternative value of `C` improves the selected model.

In Logistic Regression, `C` represents the inverse of regularization strength. Smaller values impose stronger regularization, while larger values allow greater flexibility in the fitted coefficients.

**Experimental design**

HPO01 investigated a broad logarithmic range:

`C = [0.01, 0.1, 1, 10, 100]`

HPO02 refined the promising region identified during HPO01:

`C = [0.2, 0.4, 0.6, 0.8, 1, 1.2, 1.5, 2, 3, 5]`

The remaining model parameters and feature configuration were kept unchanged.

**Representative results**

| Experiment | C | CV Accuracy | CV F1 |
|---|---:|---:|---:|
| HPO01 | 0.01 | 0.80808 | 0.71749 |
| HPO01 | 0.10 | 0.82714 | 0.76565 |
| HPO01 | 1.00 | 0.84063 | 0.78675 |
| HPO01 | 10.00 | 0.83277 | 0.77724 |
| HPO01 | 100.00 | 0.83166 | 0.77549 |
| HPO02 | 0.60 | 0.84063 | 0.78624 |
| HPO02 | 0.80 | 0.84063 | 0.78624 |
| HPO02 | 1.00 | 0.84063 | 0.78675 |

**Findings**

- Strong regularization substantially reduced accuracy and F1.
- Weakening regularization beyond `C=1.0` did not improve performance.
- Values between 0.6 and 1.0 formed a competitive performance plateau.
- `C=0.6` and `C=0.8` achieved the same observed accuracy as `C=1.0`, with slightly lower variation across folds but marginally lower F1.
- Refining the promising region did not reveal a compelling improvement over the default configuration.

**Conclusion**

Moderate regularization appears appropriate for the selected feature representation.

The results suggest that performance is relatively insensitive to small changes in regularization strength within the identified competitive region.

Further fine-grained optimization of `C` alone is unlikely to justify additional experimentation.

**Selected value:** `C=1.0`.

**Verdict:** Retain the default regularization strength.

### HPO03 — Solver and regularization type

**Objective**

Investigate whether alternative regularization types or optimization algorithms improve the selected Logistic Regression configuration.

L1, L2, and Elastic Net regularization constrain coefficients differently. L1 may produce sparse coefficient representations, while L2 generally shrinks coefficients without eliminating them. Elastic Net combines both approaches.

Different solvers support different regularization types, making their combined investigation more informative than treating them as entirely independent parameters.

**Experimental design**

The experiment compared compatible solver–penalty combinations across:

`C = [0.4, 0.6, 0.8, 1.0, 1.5]`

| Penalty | Solvers |
|---|---|
| L2 | lbfgs, newton-cg, sag, saga, liblinear |
| L1 | liblinear, saga |
| Elastic Net | saga |

Elastic Net additionally investigated:

`l1_ratio = [0.25, 0.5, 0.75]`

A total of 50 candidate configurations were evaluated.

The experiment replaced the original separate regularization-type and solver investigations, allowing compatible alternatives to be compared across several representative regularization strengths.

**Representative results**

| Solver | Penalty | C | L1 ratio | CV Accuracy | CV F1 |
|---|---|---:|---:|---:|---:|
| newton-cg | L2 | 0.8 | — | 0.84175 | 0.78790 |
| sag | L2 | 0.8 | — | 0.84175 | 0.78790 |
| saga | L2 | 0.8 | — | 0.84175 | 0.78790 |
| lbfgs | L2 | 1.0 | — | 0.84063 | 0.78675 |
| saga | Elastic Net | 0.8 | 0.25 | 0.84063 | 0.78672 |
| liblinear | L2 | 0.6 | — | 0.83726 | 0.78214 |
| liblinear | L1 | 1.0 | — | 0.83614 | 0.78120 |
| saga | L1 | 1.5 | — | 0.83502 | 0.77939 |

**Findings**

- L2 regularization produced the highest observed accuracy and F1.
- Several L2 solvers achieved identical classification metrics at equivalent regularization strengths.
- `newton-cg`, `sag`, and `saga` achieved the highest observed accuracy of 0.84175 at `C=0.8`.
- The established `lbfgs` configuration remained competitive, with an accuracy difference of only 0.00112 relative to the highest-scoring alternatives.
- Elastic Net was most competitive with a relatively small L1 contribution.
- Pure L1 regularization did not improve performance among the tested configurations.

**Interpretation**

The selected feature representation appears better suited to L2 regularization among the investigated alternatives.

However, the results do not establish whether coefficient sparsity is responsible for the weaker performance of L1. Coefficient inspection would be required to investigate this explanation.

Solver choice had relatively little influence on classification performance among the strongest configurations. Similar classification metrics do not necessarily imply identical fitted coefficients, predicted probabilities, computational efficiency, or convergence behavior.

The regularization strengths investigated were informed primarily by earlier L2 experiments. More extensive penalty-specific optimization might reveal alternative competitive configurations, but the current results provide insufficient motivation for such refinement.

**Conclusion**

Although several alternative solvers achieved marginally higher scores, the observed improvements were insufficient to justify replacing the established configuration.

**Selected configuration:** `solver="lbfgs"`, `penalty="l2"`, `C=1.0`.

**Verdict:** Retain the established solver and regularization configuration.

### HPO04 — Class weighting

**Objective**

Investigate whether assigning different weights to survivors and nonsurvivors improves classification performance, and understand the resulting precision–recall trade-offs.

**Experimental design**

The solver and regularization type were fixed to `lbfgs` and L2, respectively.

A small range of competitive regularization strengths was retained to account for potential interactions between regularization and class weighting:

`C = [0.6, 0.8, 1.0]`

Eight class-weight configurations were investigated:

- No class weighting.
- Automatic balanced class weighting.
- Class 0 weights of 1.25, 1.5, and 2.0.
- Class 1 weights of 1.25, 1.5, and 2.0.

For manually weighted configurations, the other class retained a weight of 1.0.

A total of 24 candidate configurations were evaluated.

**Representative results at C=1.0**

| Class weighting | CV Accuracy | CV Precision | CV Recall | CV F1 |
|---|---:|---:|---:|---:|
| None | 0.84063 | 0.80612 | 0.77161 | 0.78675 |
| Class 0 × 1.25 | 0.83278 | 0.81269 | 0.73372 | 0.76996 |
| Class 0 × 1.5 | 0.81818 | 0.81689 | 0.67818 | 0.74036 |
| Class 0 × 2 | 0.80699 | 0.85231 | 0.59923 | 0.70136 |
| Balanced | 0.81259 | 0.73837 | 0.80085 | 0.76561 |
| Class 1 × 1.25 | 0.82491 | 0.76653 | 0.78619 | 0.77382 |
| Class 1 × 1.5 | 0.81257 | 0.74040 | 0.79497 | 0.76420 |
| Class 1 × 2 | 0.79688 | 0.71030 | 0.80665 | 0.75241 |

**Findings**

- The unweighted configurations achieved the highest accuracy.
- `C=1.0` achieved marginally higher F1 than the other competitive unweighted configurations.
- Increasing the weight of nonsurvivors improved survivor precision while substantially reducing recall.
- Increasing the weight of survivors improved survivor recall while reducing precision.
- Class weighting had a considerably greater influence on classification performance than changes in `C` within the investigated range.
- No weighted configuration improved accuracy or F1 over the established baseline.

**Interpretation**

Class weighting changes the relative contribution of training observations to the model's objective function.

Increasing the weight of a class encourages the model to prioritize that class, but does not necessarily improve its overall ability to distinguish between classes.

The observed precision–recall trade-offs may be valuable in applications where different classification errors have different consequences.

However, Titanic's accuracy-first objective does not provide sufficient justification for accepting the associated performance losses.

**Conclusion**

Class weighting is effective at modifying classification priorities but did not improve the primary evaluation metrics.

The results also motivate investigating whether similar trade-offs can be achieved by modifying the decision threshold without retraining the model.

**Selected configuration:** `class_weight=None`.

**Verdict:** Retain the unweighted model.

### TH01 — Decision threshold optimization

**Objective**

Investigate whether adjusting Logistic Regression's default probability threshold improves classification accuracy or provides a more favorable precision–recall trade-off without modifying the fitted model.

**Experimental design**

- Model: Selected configuration from HPO04.
- Score method: `predict_proba`.
- Default threshold: 0.500.
- Candidate thresholds: 0.300–0.700, in increments of 0.025.
- Evaluation: Five-fold outer CV and five-fold inner CV.
- Selection criteria: Accuracy, followed by F1 and proximity to the default threshold.

**Representative inner-CV results**

| Threshold | Mean Accuracy | Mean F1 | Selected count |
|---|---:|---:|---:|
| 0.450 | 0.82155 | 0.77007 | 0 |
| 0.475 | 0.82688 | 0.77297 | 0 |
| 0.500 | 0.83193 | 0.77589 | 4 |
| 0.525 | 0.83193 | 0.77319 | 1 |
| 0.550 | 0.82856 | 0.76559 | 0 |

**Outer-CV performance**

| Metric | Default | Tuned | Delta |
|---|---:|---:|---:|
| Accuracy | 0.84063 | 0.83951 | −0.00112 |
| Precision | 0.80612 | 0.80745 | +0.00133 |
| Recall | 0.77161 | 0.76581 | −0.00580 |
| F1 | 0.78675 | 0.78459 | −0.00216 |

**Findings**

- Inner-CV accuracy peaked around thresholds 0.500–0.525.
- The default threshold achieved the highest mean inner-CV F1.
- Four of the five outer training subsets independently selected the default threshold.
- Threshold tuning slightly reduced outer-CV accuracy and F1.
- Lower thresholds increased survival recall, reaching 0.82309 at threshold 0.300, while reducing precision.
- Higher thresholds increased survival precision, reaching 0.89144 at threshold 0.700, while reducing recall.
- No tested threshold demonstrated a compelling improvement in accuracy.

**Interpretation**

Threshold adjustment reproduced the general precision–recall trade-offs observed during class-weight investigation without modifying the fitted model.

Changing the threshold can correct some classifications while introducing new errors elsewhere. Consequently, precision and recall may change substantially without producing a corresponding improvement in accuracy.

The experiment also demonstrated the importance of maintaining consistent evaluation partitions.

An initial experiment using shuffled outer folds suggested a small improvement from threshold tuning. After aligning the outer CV with the original unshuffled stratified evaluation, the default accuracy returned to 0.84063 and the observed improvement disappeared.

This difference was associated with the evaluation partitions rather than nested CV reducing the amount of training data available to the outer model.

**Conclusion**

The default probability threshold remains competitive for the selected Logistic Regression configuration.

Threshold adjustment provides a useful mechanism for changing classification priorities, but the accuracy-focused selection procedure did not improve accuracy or F1.

**Selected threshold:** 0.500.

**Verdict:** Retain the default threshold.

### TH02 — Class weight and threshold interaction

**Objective**

Investigate whether combining class weighting with decision threshold optimization can recover performance lost through class weighting or outperform the established unweighted model.

**Motivation**

HPO04 and TH01 demonstrated that both class weighting and threshold adjustment can modify precision–recall trade-offs.

However, these mechanisms operate differently:

- Class weighting modifies the training objective and may change the learned decision function.
- Threshold adjustment modifies the classification rule applied to an already fitted model.

For Logistic Regression, class weighting may substantially shift predicted probabilities without producing an equally substantial change in the model's ability to distinguish between classes.

Under an idealized probability reweighting assumption, a threshold compensating for class weighting relative to an original threshold of 0.5 can be expressed as:

`t = w1 / (w0 + w1)`

Where `w0` and `w1` represent the respective class weights.

This relationship provides a theoretical reference for investigating whether threshold adjustment can compensate for the classification tendency introduced by weighting.

**Experimental design**

- Model: Logistic Regression with `lbfgs`, L2, and `C=1.0`.
- Eight fixed class-weight configurations inherited from HPO04.
- Candidate thresholds: 0.200–0.800, in increments of 0.025.
- Independent nested threshold optimization for each configuration.
- Five-fold outer CV and five-fold inner CV.
- Primary selection metric: Accuracy.

The experiment was designed as exploratory screening rather than joint optimization of class weights and thresholds.

**Outer-CV performance**

| Class weighting | Default Accuracy | Tuned Accuracy | Accuracy Delta | Tuned F1 |
|---|---:|---:|---:|---:|
| None | 0.84063 | 0.83951 | −0.00112 | 0.78459 |
| Class 0 × 2 | 0.80699 | 0.83503 | +0.02803 | 0.77640 |
| Class 0 × 1.5 | 0.81818 | 0.83390 | +0.01572 | 0.77524 |
| Class 0 × 1.25 | 0.83278 | 0.83279 | +0.00001 | 0.77359 |
| Balanced | 0.81259 | 0.83501 | +0.02243 | 0.77864 |
| Class 1 × 1.25 | 0.82491 | 0.83501 | +0.01011 | 0.78046 |
| Class 1 × 1.5 | 0.81257 | 0.83390 | +0.02133 | 0.77483 |
| Class 1 × 2 | 0.79688 | 0.83166 | +0.03477 | 0.77599 |

**Threshold compensation**

| Class weighting | Theoretical threshold | Mean selected threshold |
|---|---:|---:|
| Class 0 × 2 | 0.333 | 0.360 |
| Class 0 × 1.5 | 0.400 | 0.430 |
| Class 0 × 1.25 | 0.444 | 0.475 |
| None | 0.500 | 0.505 |
| Class 1 × 1.25 | 0.556 | 0.550 |
| Class 1 × 1.5 | 0.600 | 0.615 |
| Balanced | ≈0.616 | 0.625 |
| Class 1 × 2 | 0.667 | 0.655 |

The theoretical threshold for balanced weighting is approximated using the full training dataset's class proportions. Actual balanced weights depend on the observations available during each model fit.

**Findings**

- Threshold optimization recovered a substantial portion of the accuracy lost through class weighting in six of the seven weighted configurations.
- The remaining weighted configuration experienced negligible accuracy improvement but improved F1.
- The largest accuracy recovery occurred when doubling the weight of survivors, increasing accuracy from 0.79688 to 0.83166.
- The accuracy spread across configurations decreased from 0.04375 to 0.00785 after threshold optimization.
- Mean selected thresholds closely followed the theoretical compensating thresholds.
- The expanded threshold search reproduced the unweighted results from TH01.
- No weighted configuration surpassed the unweighted baseline in accuracy or F1.
- The original unweighted model also achieved higher precision and recall than every accuracy-optimized weighted configuration.

**Additional precision–recall investigation**

Because threshold selection prioritized accuracy, the inner-CV candidates were additionally examined to identify potentially favorable precision–recall trade-offs.

For example, when requiring precision of at least 0.85:

| Metric | Unweighted | Class 0 × 1.25 |
|---|---:|---:|
| Threshold | 0.650 | 0.600 |
| Accuracy | 0.81313 | 0.81594 |
| Precision | 0.85271 | 0.85486 |
| Recall | 0.62131 | 0.62789 |
| F1 | 0.71835 | 0.72347 |

When requiring recall of at least 0.80:

| Metric | Unweighted | Class 0 × 1.25 |
|---|---:|---:|
| Threshold | 0.375 | 0.325 |
| Precision | 0.72904 | 0.73048 |
| Recall | 0.80043 | 0.80043 |

These comparisons suggest that weighting may provide slightly more favorable operating points in certain circumstances.

However, the observed improvements are small, were identified retrospectively using inner-CV results, and may be influenced by threshold grid resolution and selection variability.

They do not establish a meaningful generalization advantage over threshold adjustment alone.

**Interpretation**

The results support the hypothesis that much of the classification behavior introduced by class weighting can be compensated for through decision threshold adjustment.

The close relationship between theoretical and empirically selected thresholds provides additional evidence for this interpretation.

However, similar classification performance does not establish that weighted and unweighted models learned identical coefficients or produce identical score rankings.

The interaction may be more beneficial for other model families, particularly where class weighting can substantially change the learned decision function or model structure.

**Methodological limitation**

Threshold selection was nested independently for each fixed class-weight configuration.

Selecting the best class weight using the resulting outer-CV scores would introduce additional selection bias.

A rigorous evaluation of joint optimization would require both class-weight and threshold selection to occur within the inner validation procedure.

The current experiment serves as exploratory screening, and its results do not provide sufficient motivation for further joint optimization of Logistic Regression.

**Conclusion**

Combining class weighting with threshold optimization substantially reduced the performance differences observed during HPO04.

Nevertheless, no weighted configuration demonstrated a compelling advantage over the established unweighted model.

**Selected configuration:** `class_weight=None`, `threshold=0.500`.

**Verdict:** Retain the baseline configuration.

### Overall findings

The Logistic Regression investigation demonstrated that the feature-selected model was already competitive under its established hyperparameter configuration.

The main findings were:

- Moderate L2 regularization provides competitive performance for the selected feature representation.
- Regularization strength has a greater influence when moving outside the identified competitive region.
- Alternative solvers and regularization types did not provide compelling improvements.
- Class weighting substantially modifies precision–recall trade-offs but did not improve the primary evaluation metrics.
- Decision threshold adjustment provides an alternative mechanism for modifying classification priorities without retraining.
- Threshold adjustment can compensate for a substantial portion of the classification behavior introduced by class weighting.
- Combining class weighting and threshold optimization did not improve accuracy or F1 over the established configuration.
- Small differences in cross-validation scores should be interpreted in the context of experimental variability, selection bias, and practical requirements.

### Final selected configuration

| Parameter | Selected value |
|---|---|
| Feature configuration | `pr03__removing_fare__logreg` |
| C | 1.0 |
| Penalty | L2 |
| Solver | lbfgs |
| Class weight | None |
| Score method | predict_proba |
| Decision threshold | 0.500 |

**Final cross-validation performance**

| Metric | Mean |
|---|---:|
| Accuracy | 0.84063 |
| Precision | 0.80612 |
| Recall | 0.77161 |
| F1 | 0.78675 |
| Training accuracy | 0.84512 |

### Final conclusion

Hyperparameter and decision threshold optimization did not reveal a configuration with a sufficiently compelling improvement to justify replacing the established Logistic Regression model.

Although several alternatives achieved competitive performance, the original configuration remained a strong choice across the primary and secondary evaluation metrics.

The investigation also provided practical insights into regularization, solver selection, class weighting, threshold adjustment, and the interaction between training objectives and classification decision rules.

The established Logistic Regression configuration is therefore retained for subsequent model comparison.

**Investigation status:** Complete.

## Support Vector Classifier (SVC)

### Starting configuration

The SVC investigation builds upon the feature representation selected during Feature Selection:

`fs04__fare_fe10_full_context__svc`

The selected feature representation and preprocessing configuration were retained throughout the hyperparameter and decision threshold investigations.

| Parameter | Initial value |
|---|---|
| Kernel | RBF |
| C | 1.0 |
| Gamma | scale |
| Class weight | None |
| Decision threshold | 0.0 |

The investigation focused on the following aspects:

- Regularization strength.
- Kernel locality and its interaction with regularization.
- Alternative kernel families and kernel-specific hyperparameters.
- Class weighting and its interaction with regularization.
- Decision threshold optimization.
- Interaction between class weighting and decision threshold optimization.

In addition to improving predictive performance, the investigation aimed to develop a practical understanding of how these parameters influence model flexibility, generalization and precision–recall trade-offs.

### HPO01–02 — Regularization strength

#### Experimental design

In SVC, `C` controls the penalty associated with margin violations. Smaller values impose stronger regularization by allowing greater tolerance for violations, while larger values penalize violations more heavily, potentially favoring closer adaptation to training observations.

HPO01 investigated a broad logarithmic range of regularization strengths, while HPO02 refined the competitive region identified during HPO01.

| Experiment | Investigated C values | Candidates |
|---|---|---:|
| HPO01 | 0.01, 0.1, 1, 10, 100 | 5 |
| HPO02 | 0.2, 0.4, 0.6, 0.8, 1, 1.5, 2, 3, 5 | 9 |

The RBF kernel, `gamma="scale"` and remaining configuration parameters were retained.

#### Representative results

| Experiment | C | Train Accuracy | CV Accuracy | Accuracy Std | CV F1 |
|---|---:|---:|---:|---:|---:|
| HPO01 | 0.01 | 0.61616 | 0.61616 | 0.00232 | 0.00000 |
| HPO01 | 0.10 | 0.83333 | 0.82939 | 0.01978 | 0.76503 |
| HPO01 | 1.00 | 0.83922 | 0.83612 | 0.02068 | 0.77437 |
| HPO01 | 10.00 | 0.86139 | 0.82268 | 0.02691 | 0.74444 |
| HPO01 | 100.00 | 0.88889 | 0.81034 | 0.03602 | 0.72886 |
| HPO02 | 0.60 | 0.83782 | 0.83499 | 0.01917 | 0.77316 |
| HPO02 | 0.80 | 0.83922 | 0.83499 | 0.01917 | 0.77316 |
| HPO02 | 1.00 | 0.83922 | 0.83612 | 0.02068 | 0.77437 |
| HPO02 | 1.50 | 0.84091 | 0.83612 | 0.02068 | 0.77437 |
| HPO02 | 2.00 | 0.84231 | 0.83499 | 0.02222 | 0.77318 |
| HPO02 | 3.00 | 0.84764 | 0.82715 | 0.02402 | 0.75717 |
| HPO02 | 5.00 | 0.85522 | 0.82603 | 0.02869 | 0.75000 |

#### Findings and interpretation

Excessively strong regularization at `C=0.01` resulted in severe underfitting. Both training and validation accuracy matched the majority-class proportion, while survivor recall and F1 were zero.

Increasing C initially improved classification performance. However, beyond the competitive region, training accuracy continued increasing while validation accuracy and F1 deteriorated.

Between `C=1` and `C=100`, training accuracy increased by approximately 4.97 percentage points, while validation accuracy decreased by approximately 2.58 percentage points. The increasing training–validation gap and fold-to-fold variability are consistent with overfitting under weaker regularization.

The refined search identified a competitive region between `C=0.6` and `C=2.0`, within which validation accuracy differed by approximately 0.00113 or less.

`C=1.0` and `C=1.5` achieved identical reported validation metrics. However, the latter achieved slightly higher training accuracy without providing additional validation benefits.

Compared with the investigated Logistic Regression configurations, SVC exhibited greater sensitivity to extreme regularization strengths. This comparison remains conditional on the respective feature representations and model configurations.

Moderate regularization therefore appears appropriate for the selected RBF SVC. Further independent refinement of C was not considered necessary, although its interaction with kernel-specific parameters remained worth investigating.

**Selected value:** `C=1.0`.

### HPO03–04 — Gamma and regularization interaction

#### Experimental design

Gamma controls the locality of the RBF kernel, determining how rapidly similarity decreases with distance between observations.

Smaller gamma values generally encourage smoother decision functions, while larger values allow more localized adaptation to training observations.

Since C and gamma influence model flexibility through different mechanisms, they were investigated jointly.

| Experiment | C | Gamma | Candidates |
|---|---|---|---:|
| HPO03 | 0.6, 1, 1.5, 2 | scale, 0.001, 0.01, 0.1, 1 | 20 |
| HPO04 | 0.6, 1, 1.5, 2 | scale, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3 | 28 |

HPO03 investigated a broad gamma range, while HPO04 refined the promising region. The default `gamma="scale"` was retained as a reference in both experiments.

#### Representative results

| Experiment | C | Gamma | Train Accuracy | CV Accuracy | CV F1 |
|---|---:|---:|---:|---:|---:|
| HPO03 | 0.6 | 0.001 | 0.64339 | 0.64198 | 0.12736 |
| HPO03 | 1.0 | 0.001 | 0.75786 | 0.75425 | 0.54047 |
| HPO03 | 1.0 | 0.01 | 0.80668 | 0.79683 | 0.72245 |
| HPO03 | 2.0 | 0.01 | 0.82576 | 0.82152 | 0.75834 |
| HPO03 | 1.0 | 0.1 | 0.84091 | 0.83499 | 0.77247 |
| HPO03 | 1.5 | 0.1 | 0.84203 | 0.83612 | 0.77437 |
| HPO03 | 1.0 | 1.0 | 0.89675 | 0.80923 | 0.73610 |
| HPO03 | 2.0 | 1.0 | 0.90067 | 0.80588 | 0.73406 |
| HPO04 | 1.0 | scale | 0.83922 | 0.83612 | 0.77437 |
| HPO04 | 1.5 | scale | 0.84091 | 0.83612 | 0.77437 |
| HPO04 | 1.5 | 0.05 | 0.83810 | 0.83611 | 0.77490 |
| HPO04 | 2.0 | 0.05 | 0.83922 | 0.83611 | 0.77490 |
| HPO04 | 0.6 | 0.15 | 0.84063 | 0.83275 | 0.76932 |
| HPO04 | 1.0 | 0.2 | 0.85213 | 0.82828 | 0.75713 |
| HPO04 | 2.0 | 0.3 | 0.87150 | 0.81483 | 0.73828 |

#### Findings and interpretation

Very small gamma values produced relatively low training and validation performance, consistent with insufficient model flexibility.

At `gamma=0.001`, some configurations achieved extremely high precision but very low recall, indicating that relatively few survivors were successfully identified. Increasing C partially compensated for these limitations.

Conversely, large gamma values substantially increased training accuracy while reducing validation accuracy and F1. This deterioration became more pronounced when larger gamma values were combined with larger C values.

For example, at `gamma=1.0` and `C=2.0`, the training–validation accuracy gap reached approximately 9.48 percentage points.

The refined search identified several competitive configurations using numerical gamma values between 0.05 and 0.1.

Configurations combining `gamma=0.05` with `C=1.5` or `C=2.0` achieved marginally higher F1 than the established baseline, while maintaining practically identical accuracy. However, these improvements were insufficient to justify replacing the existing configuration.

The experiments demonstrate an important interaction between regularization strength and kernel locality:

- Increasing C can partially compensate for insufficient flexibility at small gamma values.
- Decreasing C can partially compensate for excessive flexibility at larger gamma values.
- Combining large C and gamma values increases the risk of excessive adaptation to training observations.

Although several numerical gamma values produced classification metrics similar to those obtained with `gamma="scale"`, this does not establish that their effective gamma values or learned decision functions are identical.

The effective value of `gamma="scale"` depends on the transformed training data rather than on C itself.

Overall, the coarse and refined searches successfully identified a competitive C–gamma region without demonstrating a compelling improvement over the established configuration.

**Selected configuration:** `C=1.0`, `gamma="scale"`.

### HPO05 — Kernel comparison

#### Experimental design

Following the initial RBF investigation, alternative kernel families were evaluated to determine whether different functional forms could improve classification performance.

The selected feature representation and preprocessing configuration were retained.

Four kernel families were initially investigated using kernel-specific parameter grids.

| Kernel | C | Gamma | Degree | Coef0 | Candidates |
|---|---|---|---|---|---:|
| Linear | 0.01, 0.1, 1, 10, 100 | — | — | — | 5 |
| RBF | 0.6, 1, 1.5, 2 | scale, 0.05, 0.1 | — | — | 12 |
| Polynomial | 0.1, 1, 10 | scale | 2, 3, 4 | 0, 1, 2 | 27 |
| Sigmoid | 0.1, 1, 10 | scale | — | 0, 1, 2 | 9 |

The initial search evaluated 53 configurations.

The RBF search retained representative configurations identified during HPO01–04, while the remaining kernels underwent an initial screening.

Because the best initial sigmoid configuration occurred at the boundaries of its investigated parameter ranges, two limited extensions were performed.

| Sigmoid search | C | Coef0 | Candidates |
|---|---|---|---:|
| Initial | 0.1, 1, 10 | 0, 1, 2 | 9 |
| First extension | 0.01, 0.05, 0.1, 1, 10 | −1, −0.5, 0, 1, 2 | 25 |
| Second extension | 0.01, 0.05, 0.1, 1, 10 | −2, −1.5, −1, −0.5, 0, 1, 2 | 35 |

Gamma remained fixed at `"scale"` throughout the sigmoid investigation.

The final expanded HPO05 search space contained 79 candidate configurations, including 35 sigmoid configurations.

#### Representative results

| Kernel | C | Gamma | Degree | Coef0 | CV Accuracy | CV Precision | CV Recall | CV F1 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| RBF | 1.0 | scale | — | — | 0.83612 | 0.81706 | 0.73943 | 0.77437 |
| RBF | 1.5 | 0.05 | — | — | 0.83611 | 0.81419 | 0.74233 | 0.77490 |
| Polynomial | 1.0 | scale | 2 | 2 | 0.83387 | 0.80935 | 0.74233 | 0.77263 |
| Polynomial | 1.0 | scale | 2 | 1 | 0.83387 | 0.80750 | 0.74527 | 0.77356 |
| Linear | 1.0 | — | — | — | 0.82602 | 0.79383 | 0.73645 | 0.76261 |
| Sigmoid | 0.1 | scale | — | −1.5 | 0.81817 | 0.78803 | 0.71905 | 0.75113 |

#### RBF kernel

The competitive configurations identified during HPO03–04 reproduced their previous results.

RBF achieved the highest observed accuracy and F1 among the investigated kernel families, although the established baseline did not individually maximize both metrics.

The results reinforce the suitability of the RBF kernel for the selected feature representation.

#### Linear kernel

Increasing C initially improved both training and validation performance. Performance subsequently plateaued around `C=1` and `C=10`, with no further improvement at `C=100`.

The training–validation accuracy gap remained relatively small throughout the investigation.

The best linear configuration achieved an accuracy of 0.82602, approximately 1.01 percentage points below the RBF baseline.

The limited improvement obtained through weaker regularization is consistent with the more restricted functional form of the linear kernel limiting its predictive capabilities for the selected feature representation.

#### Polynomial kernel

The polynomial kernel was the most competitive alternative to RBF.

Second-degree configurations with `C=1` achieved the highest polynomial accuracy of 0.83387, approximately 0.225 percentage points below the RBF baseline.

Higher polynomial degrees generally benefited from stronger regularization. Combining larger C values with higher degrees substantially increased the training–validation accuracy gap.

For example, at `C=10` and `coef0=2`:

| Degree | Train Accuracy | CV Accuracy | Accuracy Gap |
|---:|---:|---:|---:|
| 2 | 0.85213 | 0.82267 | 0.02946 |
| 3 | 0.86560 | 0.81373 | 0.05187 |
| 4 | 0.88917 | 0.80250 | 0.08667 |

The increasing training accuracy and simultaneous deterioration in validation performance are consistent with overfitting caused by excessive model flexibility.

These results reinforce the importance of jointly considering regularization strength and kernel-specific parameters.

Although further polynomial refinement could potentially improve performance, the investigated configurations did not demonstrate a compelling advantage over RBF.

#### Sigmoid kernel

The initial sigmoid search produced substantially weaker results than the remaining kernels.

However, the best initial configuration occurred at the lower boundaries of the investigated C and coef0 ranges, motivating a limited expansion before rejecting the kernel.

| Search | Best C | Best Coef0 | Best CV Accuracy |
|---|---:|---:|---:|
| Initial | 0.1 | 0 | 0.77553 |
| First extension | 0.05 | −1.0 | 0.80918 |
| Second extension | 0.1 | −1.5 | 0.81817 |

Across the complete investigation, sigmoid's maximum observed accuracy improved by approximately 4.26 percentage points, recovering approximately 70% of its initial accuracy gap relative to RBF.

The preferred C varied considerably depending on coef0, demonstrating an interaction between regularization strength and kernel configuration.

Extremely small C values frequently resulted in performance consistent with majority-class predictions, while several poorly performing configurations exhibited high precision accompanied by very low recall.

The final search identified a promising region surrounded by weaker configurations along both investigated parameter dimensions.

These results demonstrate that sigmoid's initially poor performance was partly attributable to the investigated hyperparameter configuration rather than necessarily to the suitability of the kernel itself.

Nevertheless, its best observed accuracy remained approximately 1.80 percentage points below the established RBF configuration. Further refinement, particularly involving gamma, was not considered justified within the current investigation scope.

#### Precision–recall trade-offs

Alternative kernels did not demonstrate a compelling improvement in precision–recall balance.

Some polynomial configurations achieved higher precision or recall than the established baseline, but these improvements were accompanied by reductions in the complementary metric.

The more balanced alternatives provided only marginal improvements in individual metrics.

No tested configuration simultaneously improved both precision and recall relative to the established RBF baseline.

#### Methodological observation

The kernel comparison was performed after the initial refinement of RBF through HPO01–04.

Although RBF remained the preferred kernel, this experimental sequence introduced a potential inefficiency. If another kernel had demonstrated substantially better performance, part of the preceding refinement could have become unnecessary.

Additionally, the alternative kernels did not receive the same degree of refinement as RBF. Consequently, the results establish RBF as the preferred kernel among the investigated configurations rather than as the universally optimal kernel for the dataset.

A broader kernel screening followed by detailed refinement of the most promising candidates would provide a more efficient investigation strategy.

This observation informed the subsequent experimental design adopted during the Logistic Regression solver–penalty investigation.

**Selected configuration:** `kernel="rbf"`, `C=1.0`, `gamma="scale"`.

### HPO06 — Class weighting

#### Experimental design

Class weighting was investigated to determine whether adjusting the relative importance of survivors and nonsurvivors could improve predictive performance or provide useful alternatives for different classification objectives.

SVC implements class weighting by scaling the effective C associated with each class. Consequently, global regularization strength and class weighting jointly influence the fitted decision boundary.

| Parameter | Investigated values |
|---|---|
| C | 0.6, 1.0, 1.5 |
| Class weight | None, balanced, custom weights favoring either class by factors of 1.25, 1.5 and 2 |
| Kernel | RBF |
| Gamma | scale |

A total of 24 configurations were evaluated.

#### Representative results

The following table presents results at `C=1.0`, ordered according to the relative emphasis on nonsurvivors and survivors. Balanced weighting is presented separately because its effective weights depend on the training fold's class distribution.

| Class weight | CV Accuracy | CV Precision | CV Recall | CV F1 |
|---|---:|---:|---:|---:|
| {0: 2, 1: 1} | 0.82270 | 0.90671 | 0.60239 | 0.72013 |
| {0: 1.5, 1: 1} | 0.83052 | 0.84963 | 0.67809 | 0.75237 |
| {0: 1.25, 1: 1} | 0.83499 | 0.82034 | 0.73069 | 0.77129 |
| None | 0.83612 | 0.81706 | 0.73943 | 0.77437 |
| {0: 1, 1: 1.25} | 0.83275 | 0.80879 | 0.73943 | 0.77078 |
| {0: 1, 1: 1.5} | 0.82267 | 0.78516 | 0.74527 | 0.76189 |
| {0: 1, 1: 2} | 0.79686 | 0.71759 | 0.78905 | 0.74731 |
| balanced | 0.81484 | 0.76835 | 0.75115 | 0.75572 |

#### Findings and interpretation

No weighted configuration surpassed the unweighted baseline in either accuracy or F1.

Mild class weighting remained competitive, while stronger weighting produced increasingly pronounced precision–recall trade-offs.

The observed trade-offs were asymmetric.

Prioritizing nonsurvivors produced substantial improvements in survivor precision while maintaining relatively competitive accuracy. Conversely, prioritizing survivors produced smaller improvements in recall and generally required a greater sacrifice in precision and accuracy.

The interaction between C and class weighting also produced several noteworthy configurations:

| C | Class weight | CV Accuracy | CV Precision | CV Recall | CV F1 |
|---:|---|---:|---:|---:|---:|
| 1.0 | None | 0.83612 | 0.81706 | 0.73943 | 0.77437 |
| 1.5 | {0: 2, 1: 1} | 0.82719 | 0.90871 | 0.61411 | 0.72851 |
| 1.5 | {0: 1, 1: 2} | 0.80359 | 0.72180 | 0.80665 | 0.75720 |

The highest observed precision of 0.90871 was achieved while retaining an accuracy of 0.82719, approximately 0.89 percentage points below the unweighted baseline.

The highest observed recall of 0.80665 required a comparatively larger accuracy reduction of approximately 3.25 percentage points.

Compared with the investigated Logistic Regression configurations, SVC demonstrated a particularly favorable precision–accuracy trade-off when prioritizing nonsurvivors. Its apparent advantage when prioritizing recall was less pronounced.

The asymmetric behavior may reflect a combination of class imbalance, class separability, feature representation and the characteristics of the RBF decision boundary. The experiments do not isolate their individual contributions.

Stronger weighting was frequently associated with increased training–validation accuracy gaps and metric variability, although no compelling evidence of severe overfitting was observed.

Recall exhibited the greatest fold-to-fold variability, particularly under stronger survivor weighting. Its standard deviation reached approximately 0.09230 for the configuration combining `C=1.5` with twice the survivor weight, compared with 0.06574 for the established baseline.

Although class weighting did not improve the project's primary metric, several configurations demonstrated useful alternatives for applications with different misclassification priorities.

This motivated further investigation into whether similar trade-offs could be achieved through threshold adjustment alone, and whether threshold optimization could compensate for the accuracy losses introduced by weighting.

**Selected class weight:** `None`.

### TH01 — Decision threshold optimization

#### Experimental design

Decision threshold optimization was investigated independently of class weighting to determine whether the selected SVC could benefit from an alternative classification cutoff.

Unlike the probability-based threshold used during the Logistic Regression investigation, SVC's decision function produces scores associated with its margin-based classification objective.

| Parameter | Value |
|---|---|
| Kernel | RBF |
| C | 1.0 |
| Gamma | scale |
| Class weight | None |
| Score method | decision_function |
| Default threshold | 0.0 |
| Threshold range | −1.0 to 1.0 |
| Threshold increment | 0.1 |
| Threshold candidates | 21 |
| Outer CV | 5 folds |
| Inner CV | 5 folds |
| Optimization metric | Accuracy |

Candidate thresholds were evaluated using inner out-of-fold predictions, with the selected thresholds subsequently evaluated on their corresponding outer validation folds.

#### Representative inner results

| Threshold | Accuracy | Precision | Recall | F1 | Selected count |
|---:|---:|---:|---:|---:|---:|
| −1.0 | 0.70006 | 0.57308 | 0.85818 | 0.68717 | 0 |
| −0.9 | 0.78956 | 0.70569 | 0.77558 | 0.73888 | 0 |
| −0.5 | 0.81987 | 0.77627 | 0.74560 | 0.76054 | 0 |
| −0.2 | 0.82912 | 0.80011 | 0.73975 | 0.76862 | 0 |
| −0.1 | 0.83165 | 0.80676 | 0.73829 | 0.77088 | 0 |
| 0.0 | 0.83389 | 0.81247 | 0.73756 | 0.77307 | 4 |
| 0.1 | 0.83361 | 0.81383 | 0.73463 | 0.77208 | 0 |
| 0.2 | 0.83333 | 0.81773 | 0.72805 | 0.77018 | 1 |
| 0.3 | 0.83193 | 0.81907 | 0.72147 | 0.76712 | 0 |
| 0.5 | 0.82492 | 0.82722 | 0.68786 | 0.75101 | 0 |
| 0.9 | 0.78872 | 0.90052 | 0.50582 | 0.64731 | 0 |
| 1.0 | 0.76122 | 0.91920 | 0.41446 | 0.57124 | 0 |

#### Outer cross-validation results

| Metric | Default | Tuned |
|---|---:|---:|
| Accuracy | 0.83612 ± 0.02312 | 0.83612 ± 0.02312 |
| Precision | 0.81706 ± 0.02733 | 0.81706 ± 0.02733 |
| Recall | 0.73943 ± 0.07350 | 0.73943 ± 0.07350 |
| F1 | 0.77437 ± 0.04311 | 0.77437 ± 0.04311 |

The default threshold of 0.0 was selected in four outer folds, while a threshold of 0.2 was selected in the remaining fold.

#### Findings and interpretation

The default threshold achieved the highest mean inner accuracy and F1.

A competitive accuracy region was observed between approximately −0.1 and 0.3, within which accuracy remained within 0.23 percentage points of the best observed result.

Increasing the threshold improved precision at the expense of recall, while decreasing it produced the opposite effect.

However, the magnitude of these changes was not uniform across the investigated range. Performance deterioration became increasingly pronounced near the extremes, with a particularly sharp decrease in accuracy and precision between thresholds −0.9 and −1.0.

This behavior may indicate a concentration of decision scores near the margin values of −1 and +1. The actual score distributions were not directly examined.

Threshold optimization produced no measured improvement in outer cross-validation performance. All reported outer means and standard deviations remained identical to those obtained using the default threshold.

The preliminary comparison with HPO06 also suggested that threshold adjustment provided less favorable precision–recall trade-offs than class weighting, particularly when prioritizing precision.

However, this comparison remained exploratory because HPO06 validation metrics and TH01 inner out-of-fold metrics were obtained under different evaluation procedures.

The results provided additional motivation to investigate class weighting and threshold optimization under a common evaluation framework.

**Selected decision threshold:** `0.0`.

### TH02 — Class weight and decision threshold interaction

#### Experimental design

The final investigation examined whether threshold optimization could compensate for the performance changes introduced by class weighting and whether weighted SVC configurations could provide more favorable precision–recall trade-offs than threshold adjustment alone.

The selected RBF configuration was retained, with `C=1.0` and `gamma="scale"`.

Eight class-weight configurations were independently evaluated using nested cross-validation.

| Parameter | Value |
|---|---|
| Score method | decision_function |
| Default threshold | 0.0 |
| Threshold range | −1.5 to 1.5 |
| Threshold increment | 0.05 |
| Threshold candidates per configuration | 61 |
| Class-weight configurations | 8 |
| Outer CV | 5 folds |
| Inner CV | 5 folds |
| Optimization metric | Accuracy |

The threshold range was expanded and refined relative to TH01 to accommodate potential changes in decision-score distributions introduced by class weighting.

#### Outer cross-validation results

| Class weight | Default Accuracy | Tuned Accuracy | Accuracy Delta | Tuned F1 |
|---|---:|---:|---:|---:|
| {0: 2, 1: 1} | 0.82270 | 0.82159 | −0.00110 | 0.72581 |
| {0: 1.5, 1: 1} | 0.83052 | 0.82828 | −0.00224 | 0.75772 |
| {0: 1.25, 1: 1} | 0.83499 | 0.83277 | −0.00223 | 0.76621 |
| None | 0.83612 | 0.83612 | 0.00000 | 0.77380 |
| {0: 1, 1: 1.25} | 0.83275 | 0.83275 | −0.00001 | 0.76940 |
| {0: 1, 1: 1.5} | 0.82267 | 0.82939 | +0.00672 | 0.76401 |
| {0: 1, 1: 2} | 0.79686 | 0.81481 | +0.01795 | 0.75600 |
| balanced | 0.81484 | 0.83051 | +0.01567 | 0.76650 |

Accuracy deltas were calculated before rounding the reported mean metrics.

#### Accuracy recovery

No weighted and tuned configuration surpassed the unweighted baseline in accuracy or F1.

Threshold optimization retained the accuracy of the unweighted configuration but produced a marginally lower F1.

Accuracy recovery was asymmetric. Configurations emphasizing nonsurvivors experienced small accuracy reductions after tuning, while configurations emphasizing survivors generally benefited from threshold adjustment, particularly under stronger weighting.

Balanced weighting also recovered a substantial proportion of its initial accuracy loss.

The accuracy spread across weighting configurations decreased from 0.03926 to 0.02131, representing a reduction of approximately 45.7%.

For comparison, the corresponding reduction observed during the Logistic Regression investigation was approximately 82.1%.

Although the selected SVC initially exhibited a smaller accuracy spread across weighting configurations, threshold optimization was considerably less effective at compensating for those differences.

This suggests that the effects of class weighting on SVC may not be as readily compensated for through threshold adjustment alone.

#### Threshold compensation

| Class weight | Mean Selected Threshold | Selected Range |
|---|---:|---:|
| {0: 2, 1: 1} | −0.22 | −0.40 to 0.00 |
| {0: 1.5, 1: 1} | −0.18 | −0.30 to 0.05 |
| {0: 1.25, 1: 1} | −0.01 | −0.10 to 0.25 |
| None | 0.10 | 0.00 to 0.25 |
| {0: 1, 1: 1.25} | 0.22 | 0.10 to 0.40 |
| {0: 1, 1: 1.5} | 0.31 | 0.20 to 0.55 |
| {0: 1, 1: 2} | 0.45 | 0.25 to 0.60 |
| balanced | 0.43 | 0.30 to 0.55 |

Mean selected thresholds systematically increased as the relative emphasis on survivors increased.

This demonstrates the expected compensating relationship between class weighting and threshold adjustment. Greater survivor weighting was generally accompanied by a more restrictive classification threshold, while greater nonsurvivor weighting was accompanied by a less restrictive threshold.

Despite this consistent directional relationship, threshold compensation did not consistently recover predictive performance.

No selected threshold approached the boundaries of the investigated range, providing no immediate motivation to expand the search further for accuracy optimization.

#### Additional precision–recall investigation

Since accuracy-oriented threshold optimization did not improve the established configuration, the inner candidate results were additionally examined under alternative minimum precision and recall requirements.

This investigation aimed to determine whether class weighting could provide useful operating points beyond those obtainable through threshold adjustment alone.

**Minimum precision requirement: 0.90**

| Class weight | Threshold | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| None | 0.90 | 0.78872 | 0.90052 | 0.50582 | 0.64731 |
| {0: 2, 1: 1} | −0.05 | 0.82435 | 0.90333 | 0.60816 | 0.72615 |

Under this requirement, the weighted configuration achieved approximately 10.23 percentage points higher recall while maintaining slightly higher precision.

Accuracy and F1 also improved by approximately 3.56 and 7.88 percentage points, respectively.

**Minimum recall requirement: 0.80**

| Class weight | Threshold | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| None | −1.00 | 0.70006 | 0.57308 | 0.85818 | 0.68717 |
| {0: 1, 1: 2} | −0.30 | 0.79461 | 0.70413 | 0.80190 | 0.74971 |

Under this requirement, the weighted configuration achieved approximately 13.11 percentage points higher precision while satisfying the minimum recall constraint.

However, the configurations achieved different recall levels, and the sharp changes in performance near the negative margin may have limited the quality of the available unweighted operating points.

Several weighted configurations provided more favorable observed trade-offs, particularly under demanding precision or recall requirements.

Unlike the relatively small differences observed during the Logistic Regression investigation, some SVC configurations demonstrated substantial improvements within the investigated candidate grid.

These findings are consistent with the distinction between threshold adjustment and class weighting:

- Threshold adjustment changes the classification cutoff without changing the relative ordering of an already fitted model's decision scores.
- Class weighting modifies the training objective and can consequently change the fitted decision boundary and the relative ordering of decision scores.

Class weighting may therefore improve certain classification capabilities without improving maximum observed accuracy.

Nevertheless, these comparisons remain exploratory. The constraints and operating points were selected retrospectively from inner results and were not independently evaluated on outer validation folds.

The finite threshold grid may also have affected the quality of the available operating points. The results do not independently establish improvements in ranking quality or generalization under alternative classification objectives.

#### Decision-score behavior

The extended threshold range confirmed the pronounced changes in predictive performance near the negative margin initially observed during TH01.

For the unweighted configuration, increasing the threshold from −1.05 to −1.00 increased mean inner accuracy from 0.44697 to 0.70006, a difference of approximately 25.31 percentage points.

Similar behavior was observed across weighted configurations.

These results suggest a concentration of decision scores near −1, consistent with SVC's margin-based training objective.

Although the actual score distributions were not directly examined, this observation highlights a potential limitation of uniformly spaced threshold grids.

Equal changes in decision threshold do not necessarily produce equally sized changes in classification behavior. Score-distribution-based candidate selection, adaptive threshold refinement or evaluating thresholds between distinct decision scores may provide more efficient coverage in future investigations.

#### Conclusion

Class weighting combined with decision threshold optimization did not improve the selected SVC configuration for the project's accuracy-oriented objective.

Nevertheless, the investigation revealed promising applications of class weighting for objectives requiring particularly high precision or recall.

Further joint optimization was not considered necessary within the current project scope.

**Selected class weight:** `None`.

**Selected decision threshold:** `0.0`.

#### Supplementary Investigation — Pareto Analysis

**Objective**

Investigate the available classification trade-offs across all TH02 class-weight and threshold combinations, identify non-dominated operating points, and assess whether class weighting expands the observed operating frontier beyond threshold adjustment alone.

**Methodology**

Pareto dominance was evaluated across the 488 summarized inner-CV operating points using two objective sets:

- Precision and recall (PR).
- Accuracy, precision and recall (APR).

A candidate was considered dominated if another candidate achieved equal or superior performance across every objective and strictly superior performance in at least one.

All objectives were maximized, and dominance was evaluated before rounding the aggregated metrics.

**Frontier comparison**

| Objective set | Total candidates | Non-dominated | Dominated |
|---|---:|---:|---:|
| Precision–Recall | 488 | 120 | 368 |
| Accuracy–Precision–Recall | 488 | 120 | 368 |

Both objective sets produced identical frontiers, eliminating 75.41% of the investigated candidates.

Introducing accuracy as a third objective did not preserve any additional operating points. This indicates that, within the investigated candidates, precision and recall were sufficient to identify the non-dominated alternatives under all three classification objectives.

Accuracy nevertheless remains relevant when ranking and selecting among these alternatives.

**Class-weight contributions**

| Class weight | Total candidates | Frontier candidates |
|---|---:|---:|
| {0: 2, 1: 1} | 61 | 37 |
| {0: 1.5, 1: 1} | 61 | 13 |
| {0: 1.25, 1: 1} | 61 | 12 |
| None | 61 | 4 |
| {0: 1, 1: 1.25} | 61 | 3 |
| {0: 1, 1: 1.5} | 61 | 9 |
| {0: 1, 1: 2} | 61 | 28 |
| balanced | 61 | 14 |

The two strongest custom class weights contributed 65 of the 120 non-dominated candidates (54.17%), while the unweighted configuration contributed only four.

These counts describe contributions to the sampled frontier rather than relative model quality, as they are influenced by threshold spacing, score distributions and potentially equivalent operating points.

**Unweighted versus combined frontier**

Comparison between the individual unweighted frontier and the combined frontier revealed three general regions:

![alt text](image.png)

- **High precision:** Class weighting expanded the available operating points, particularly when maintaining high precision while improving recall.
- **Intermediate operating region:** The frontiers became considerably closer near the region associated with maximum accuracy, indicating limited additional benefit from weighting.
- **High recall:** Class weighting improved achievable precision under demanding recall requirements, although both frontiers deteriorated and eventually converged as recall approached 1.0.

These observations reinforce the constrained operating-point comparisons performed during TH02.

Class weighting provided its most substantial advantages away from the accuracy-optimal operating region, supporting its usefulness for alternative classification objectives rather than overall accuracy improvement.

**Constrained Pareto exploration**

As a practical demonstration, minimum precision and recall requirements of 0.85 and 0.65, respectively, were imposed before calculating the APR frontier.

Three non-dominated candidates satisfied these requirements:

| Class weight | Threshold | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| {0: 1.5, 1: 1} | 0.15 | 0.82744 | 0.86150 | 0.65785 | 0.74464 |
| {0: 2, 1: 1} | -0.40 | 0.82576 | 0.85254 | 0.66079 | 0.74372 |
| {0: 1.25, 1: 1} | 0.40 | 0.82520 | 0.85301 | 0.65932 | 0.74314 |

The moderate nonsurvivor-weighted configuration provided the highest accuracy, precision and F1, while the strongest nonsurvivor-weighted configuration provided the highest recall.

This demonstrates how constrained Pareto analysis can reduce the candidate space while preserving alternatives with distinct comparative advantages.

**Conclusion**

Pareto analysis reinforced the findings of TH02 without introducing a reason to modify the selected SVC configuration.

Although class weighting did not improve accuracy-oriented optimization, it expanded the observed precision–recall frontier, particularly under more demanding classification requirements.

The identical PR and APR frontiers also demonstrate that introducing additional objectives does not necessarily provide additional analytical value when those objectives are closely related.

These findings remain exploratory and conditional on the investigated configurations, threshold grid and aggregated inner-CV results. Exact numerical dominance does not account for statistical uncertainty or practical significance, and the identified operating points have not undergone independent constrained validation.

The unweighted RBF SVC with C=1, gamma="scale" and the default decision threshold of 0 remains the selected configuration.

### Overall findings

The hyperparameter and decision threshold investigations did not identify a compelling improvement over the configuration established during Feature Selection.

However, the experiments provided several useful insights into the behavior and optimization of SVC.

#### Regularization and model flexibility

SVC demonstrated sensitivity to both excessively strong and excessively weak regularization.

Extremely small C values resulted in severe underfitting, while larger values frequently increased training performance at the expense of validation performance.

A competitive regularization region was identified around the default value of `C=1.0`.

The interaction between C and gamma demonstrated that regularization strength should not necessarily be optimized independently of kernel-specific parameters.

Similar interactions were observed between C and polynomial degree, sigmoid coef0, and class weighting.

#### Kernel suitability and search methodology

RBF remained the most competitive kernel among the investigated configurations, with polynomial providing the strongest alternative.

The sigmoid investigation demonstrated the importance of examining promising configurations located at search boundaries before rejecting a model configuration.

Although the extended search did not change the selected kernel, it substantially improved sigmoid's observed performance.

The experimental sequence also highlighted the potential inefficiency of refining a particular kernel before screening alternative kernel families.

A broad screening followed by targeted refinement would provide a more efficient approach for future SVC investigations.

#### Class weighting and decision thresholds

Class weighting provided meaningful control over the precision–recall balance, with particularly favorable precision–accuracy trade-offs when emphasizing nonsurvivors.

Decision threshold adjustment also provided control over classification priorities, but appeared less effective than class weighting in certain operating regions.

Although threshold compensation occurred systematically, it recovered accuracy less consistently than during the Logistic Regression investigation.

The constrained precision–recall comparisons suggest that class weighting may provide benefits beyond merely shifting the effective classification cutoff.

These findings remain conditional on the investigated configurations and require independent evaluation before being used to support alternative classification objectives.

#### Threshold sensitivity

The investigation revealed substantial differences in threshold sensitivity across the SVC decision-score range.

Particularly sharp performance changes near the negative margin suggest that uniformly spaced threshold grids may provide inefficient coverage of relevant operating points.

Future threshold investigations may benefit from incorporating the observed decision-score distribution into candidate selection.

#### Comparison with Logistic Regression

| Observed behavior | Logistic Regression | RBF SVC |
|---|---|---|
| Accuracy improvement from class weighting | None | None |
| Accuracy improvement from threshold optimization | None | None |
| Accuracy spread reduction through threshold tuning | 82.1% | 45.7% |
| Threshold compensation | Strong | Partial |
| Additional observed precision–recall benefits from weighting | Limited | Promising in certain operating regions |
| Threshold score type | Probability | Decision function |
| Observed threshold sensitivity | Relatively gradual | Pronounced near margin values |

These differences describe the behavior of the investigated models and feature representations on the Titanic dataset. They should not be interpreted as universal properties of either algorithm.

### Final selected configuration

The established SVC configuration was retained without hyperparameter or decision threshold modifications.

| Parameter | Selected value |
|---|---|
| Source feature configuration | fs04__fare_fe10_full_context__svc |
| Kernel | RBF |
| C | 1.0 |
| Gamma | scale |
| Class weight | None |
| Decision threshold | 0.0 |

#### Final cross-validation performance

| Metric | Mean | Standard deviation |
|---|---:|---:|
| Accuracy | 0.83612 | 0.02068 |
| Precision | 0.81706 | 0.02445 |
| Recall | 0.73943 | 0.06574 |
| F1 | 0.77437 | 0.03856 |
| Train Accuracy | 0.83922 | — |

The reported standard deviations follow the population standard deviation convention used during hyperparameter evaluation.

The selected configuration maintains competitive predictive performance, a relatively small training–validation accuracy gap and a favorable balance between precision and recall for the project's accuracy-oriented objective.

Although several alternative configurations demonstrated useful behavior, none provided sufficient evidence of improved performance to justify replacing the established configuration.

The investigation remains conditional on the selected feature representation, preprocessing configuration, evaluation procedure and investigated parameter ranges. Repeated configuration selection using the same dataset also limits the interpretation of the reported validation performance as an independent estimate of generalization.

**Final verdict:** Retain the established SVC configuration. No further hyperparameter or decision threshold optimization is considered necessary within the current investigation scope.

## Lessons learned

- Recovering missing information (cabin, Age Imputation).
- finding hidden information (title).
- Changing representation of existing information (age_bin)

Hypothesis ✓ Confirmed
Hypothesis ✗ Rejected
Hypothesis ~ Partially confirmed