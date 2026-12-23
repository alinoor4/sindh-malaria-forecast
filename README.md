# Forecasting malaria in Sindh, Pakistan

Every week, Pakistan's National Institute of Health publishes a PDF with the suspected malaria cases in each district. This project reads 183 of those PDFs (May 2023 to November 2026) and keeps the 175 that pass every check. It then tests how well malaria in each of Sindh's 30 districts can be forecast one to four weeks ahead.

**Result: in 2026 the model's average miss was 17% smaller than the simplest rule, "same as last week" (95% interval: 6% to 28% smaller).** That is a miss of 257 cases instead of 310, where a district reports 1,719 a week on average. The model was chosen on 2025 data, and this comparison was fixed before any model was scored on 2026.

![Weekly suspected malaria cases in Sindh from 2023 to 2026, with the 2026 forecasts](forecast.png)

*Gaps in the black line are weeks whose bulletin failed a check.*

## Results for 2026

Average miss, in cases per district and week, over 5,760 forecasts:

| Method | 1 week ahead | 2 weeks | 3 weeks | 4 weeks | Average |
|---|---|---|---|---|---|
| Same week last year | 624 | 624 | 624 | 624 | 624 |
| Same as last week | 242 | 291 | 344 | 364 | 310 |
| Linear model | 225 | 266 | 304 | 333 | 282 |
| Boosting, no Eid dates | 243 | 277 | 299 | 327 | 287 |
| **Boosting** | **210** | **246** | **271** | **301** | **257** |
| Boosting + rain | 207 | 250 | 270 | 302 | 258 |

- **Boosting beats "same as last week"** in 25 of 30 districts. Leaving out Eid weeks, its miss is still 11% smaller (interval: 1% to 21%).
- **It is not clearly better than the linear model.** Its miss is 9% smaller, but the interval runs from 22% smaller to 4% larger.
- **Eid weeks are different.** Reported cases drop in every one of them, probably because clinics close. Knowing the dates cut the miss by 10%, but the interval (22% smaller to 1% larger) means 2026 alone does not settle whether it helps, or by how much. Any gain here comes from predicting reporting, not malaria. The model also overdid the drop in March 2026: 20,138 cases forecast four weeks ahead, 33,976 reported.
- **Rain did not help** (interval: 4% smaller to 4% larger). That does not show rain is unimportant for malaria. The model had one rain value for the whole province and only about three monsoon seasons to learn from. In a trial on 2025, rain and temperature for each district did not improve boosting either (that code is not in this repository).

"Boosting" is gradient-boosted decision trees and the linear model is ridge regression, both from scikit-learn. The intervals come from resampling blocks of eight weeks, because errors in nearby weeks are related.

In 2025, the year used to choose the model, the gain was also 17% (interval: 4% to 30%). Both years are in [data/scores.csv](data/scores.csv).

## Data

The PDFs are made for reading, so the code finds each count by its position on the page. It uses a table only if:

- all 30 districts are listed
- the districts add up to the totals the bulletin prints, both under the table and in its national summary
- the table's title names the right week

175 of the 183 bulletins pass. The other eight contradict themselves, so they are left out rather than corrected:

| Problem | Bulletins |
|---|---|
| The two printed totals disagree | 2023 weeks 24, 27 and 42; 2024 week 2; 2025 week 13 |
| The districts do not add up to the printed total | 2024 weeks 12 and 31 |
| The title names another week | 2025 week 16 |

In two accepted bulletins (2024 week 13 and 2025 week 21) the total under the table could not be read, so only the national summary was compared.

In six bulletins (2025 weeks 21 to 26) the printed total also includes 9 to 33 cases from laboratories and private hospitals. They count in the check, but they belong to no district and are not in the dataset.

| File | What it holds |
|---|---|
| [data/malaria.csv](data/malaria.csv) | Suspected cases by district and week: 5,250 rows, 10.4 million cases |
| [data/checks.csv](data/checks.csv) | The check result for every bulletin |
| [data/rain.csv](data/rain.csv) | Rain in Sindh for each 10-day period |
| [data/forecasts.csv](data/forecasts.csv) | Every 2025 and 2026 forecast next to the reported count |
| [data/scores.csv](data/scores.csv) | Average misses by year, method and weeks ahead |

## How the forecast works

For each district, the model sees the latest count, how it changed over the past one, two and four weeks, what happened at the same time last year, the season, and whether Eid falls in the latest or the forecast week. It predicts how much the count will grow or shrink. There is one model for each number of weeks ahead. Each learns from all 30 districts and is refitted every four weeks.

Where a bulletin was rejected, the last accepted count stands in for up to three weeks. "Same as last week" repeats the latest count for all four weeks ahead.

A forecast must never see the future, so a test replaces all later data with wrong numbers and checks that no forecast moves.

## Limits

- **These are suspected cases, not confirmed ones.** A change can come from testing, reporting or clinic visits as well as from malaria.
- **This is not a live forecast.** "Weeks ahead" counts from the latest week of data, but the 2026 PDFs were created a median of 22 days after the week they cover. By then, the first three forecast weeks are over and the fourth is starting.
- **The history is short:** one province, and three monsoon seasons before the 2026 test.
- **2026 was not completely unseen.** No model was scored on it until the design was fixed, but its counts had been looked at while checking the PDFs for errors.
- **Dates come from week numbers.** They are read as ISO weeks (Monday to Sunday). The first bulletin also prints its dates, and they match.
- **Others have made datasets from these bulletins too.** This is not the first.

## Run it

Tested with Python 3.14.

```bash
python -m venv .venv
source .venv/bin/activate    # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
python forecast.py           # about a minute, uses the data in this repository
pytest
```

To rebuild the data from the PDFs, run `python download.py` (about 500 MB) and then `python extract.py`. This also adds any newer bulletins, so the results will change.

## Sources

- Malaria: [weekly bulletins](https://www.nih.org.pk/phb/weekly-bulletin) of the National Institute of Health, Pakistan.
- Rain: CHIRPS satellite estimates from the Climate Hazards Center (UC Santa Barbara) and the World Food Programme, through the [Humanitarian Data Exchange](https://data.humdata.org/dataset/pak-rainfall-subnational), CC BY. Only the values for Sindh are kept.
