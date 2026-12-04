# housing-price-prediction

![tests](https://github.com/Slock27/housing-price-prediction/actions/workflows/tests.yml/badge.svg)

Predicting California home values with ML, plus a FastAPI service to serve the model. I did AI work on a real estate investment team last summer, and one thing that kept bugging me was how we tested models. So the main question here is:

**How good is a price model at a place it has never seen?**

![random vs spatial](assets/random_vs_spatial.png)

Turns out the answer depends a lot on how you split the data.

## The problem with random splits

The usual approach is to randomly split the rows into train and test. But houses on the same street have nearly the same price. With a random split, the model basically gets to peek at the neighbors of every test house, which isn't what happens when you're pricing a new area.

So I also tested with a **spatial split**: I cluster the map into 25 regions with k-means and hold out whole regions at a time (5-fold GroupKFold). The model never sees any house from the region it's tested on.

| model | random split MAE | spatial split MAE | how much worse |
|---|---|---|---|
| median baseline | $76,831 | $77,729 | +1% |
| ridge regression | $39,128 | **$40,947** | +5% |
| pytorch mlp | $28,380 | $51,118 | +80% |
| gradient boosting | **$26,496** | $45,037 | +70% |
| gradient boosting (tuned) | $28,515 | $43,459 | +52% |

What I took from this:
- **The fancy models were mostly memorizing location.** Gradient boosting and the MLP look great on a random split, but most of that came from knowing what the neighbors cost.
- **On brand-new regions, plain ridge regression wins.** It can't memorize neighborhoods, so it learns the general stuff (income, house size, distance to cities), and that transfers.
- **The random split overestimates how good gradient boosting is by about 70%.** If I'd only reported the random number ($26k), I'd have been way too confident.
- So which model to use depends on the job. For areas you already have data on, gradient boosting. For a new market, ridge, or at least don't trust the random-split number.

![error map](assets/error_map.png)

The right map shows where the tuned model gets it wrong when a region is held out. It underprices along the coast and overprices parts of the Central Valley, which makes sense: coastal premiums are hard to guess from a region you haven't seen.

## Data + cleaning

[California housing data](https://github.com/ageron/handson-ml2/tree/master/datasets/housing) from the 1990 census. Each row is a block group (a neighborhood of roughly 600–3,000 people), not a single house.

Things I had to deal with:
- **Capped prices.** 4.7% of rows are exactly $500,001 because the census capped values there, so the true price is unknown (could be $600k or $2M). I dropped them instead of letting the model learn a fake ceiling, which leaves 19,675 rows.
- **207 missing bedroom counts.** I filled them using the typical bedrooms-to-rooms ratio instead of one global median, since a 3,000-room block shouldn't get the same count as a 300-room one.
- **Outliers.** One block has 1,243 people per household (probably a dorm or prison), so per-household features are clipped at the 99th percentile.
- **Log target.** I predict log(price) so errors are relative. Being off by $50k matters a lot more on a $100k home than on a $450k one.

Features I added: rooms per household, bedroom ratio, people per household, and distance to SF, LA, San Diego, San Jose and Sacramento (haversine).

![feature importance](assets/feature_importance.png)

Permutation importance on a held-out region: median income matters most by a lot, then household size. Raw latitude/longitude matter less once a region is held out, which fits the "it was memorizing location" story.

## Models

- **median baseline**: always guess the median, as a sanity check
- **ridge regression**: linear model, standardized features
- **gradient boosting**: sklearn's HistGradientBoostingRegressor
- **pytorch mlp**: 3 hidden layers of 256 units with batchnorm, SiLU, dropout and Huber loss, AdamW + one-cycle LR. Wrapped so it works with the same CV code as the sklearn models

**Hyperparameter tuning:** 30-trial random search over learning rate, tree size, leaf size, L2 and number of iterations. I tuned *using spatial CV*, so it picked a more conservative model (smaller trees, lower learning rate). That made it about 3.5% better on new regions but a bit worse on the random split, which is the right trade if you care about new areas.

## API

```
uvicorn housing.api:app --reload
```

Then open http://localhost:8000/docs for the interactive Swagger page.

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "longitude": -122.25, "latitude": 37.85, "housing_median_age": 30,
  "total_rooms": 2000, "total_bedrooms": 400, "population": 1000,
  "households": 380, "median_income": 5.2, "ocean_proximity": "NEAR BAY"}'
```

It validates input with pydantic (for example, coordinates have to be inside California), has a `/predict/batch` endpoint for up to 1,000 rows, and returns 422 on bad input. One bug I hit: the API processes one row at a time, but my feature code originally used the *batch's* median and 99th percentile, which doesn't work on a single row. I switched to fixed values computed from the training set, and there's a test (`test_single_row_matches_batch`) that checks a row gets the same features alone as in a batch.

## Running it

```
pip install -e ".[dev]"
pytest                               # 16 tests
python scripts/run_experiment.py     # all models x both splits + tuning (~15 min on a laptop, mostly the MLP)
python scripts/make_plots.py
```

## Limitations

- 1990 data, so the dollar amounts are old. The method is what I care about here, not the prices.
- Block groups, not individual houses.
- Dropping the capped rows means the model can't predict above $500k.

## TODO

- try a spatial lag feature (average price of the nearest *training* neighbors) and see if it closes the gap without leaking
- quantile regression so the API can return a price range instead of one number
- Dockerfile
