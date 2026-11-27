# California Housing Clustering

A small machine learning demo that groups California neighborhoods into six regions based on location and income, then trains models to predict which region a neighborhood belongs to.

## What it does

1. Loads the California Housing dataset (20,640 neighborhoods from the 1990 census, one row per census block group) and keeps three columns: latitude, longitude, and median income.
2. Splits the data into training (80%) and test (20%) sets.
3. Uses K-Means clustering to sort the neighborhoods into six groups, then plots the groups on a map-style scatter plot.
4. Trains three classifiers to predict each neighborhood's group: Logistic Regression, Random Forest, and K-Nearest Neighbors.
5. Saves the K-Means model and the best classifier (Random Forest) to the `models/` folder.

## Results

| Model | Test accuracy |
| --- | --- |
| Random Forest | 99.56% |
| K-Nearest Neighbors | 99.22% |
| Logistic Regression | 99.10% |

The group labels come from K-Means itself, so these scores show that the six groups have clean boundaries that any classifier can learn. They are not a prediction of anything in the real world. Random Forest did slightly better and also works without scaling the data first, which Logistic Regression and K-Nearest Neighbors need.

## Tools used

Python, pandas, scikit-learn, seaborn, matplotlib

## Project layout

- `src/explore.ipynb`: the full walkthrough, from loading the data to saving the models
- `models/kmeans_model.pkl`: the trained K-Means clustering model
- `models/best_classifier.pkl`: the trained Random Forest classifier
- `requirements.txt`: the Python packages needed to run the notebook

## Run it yourself

You need Python 3.11 or newer and an internet connection, because the notebook downloads the dataset when it runs.

```bash
git clone https://github.com/AdrianArmendarizKY/california-housing-clustering.git
cd california-housing-clustering
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then open `src/explore.ipynb` in VS Code or Jupyter and run all the cells.
