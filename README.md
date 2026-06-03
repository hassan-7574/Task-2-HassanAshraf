# Project 2 - Data Classification Using AI

My second project for the DecodeLabs internship. The goal was to build a basic
classification model on a small dataset and go through the full supervised
learning pipeline: load the data, split it, train a model, and check how good
it actually is.

I used the classic **Iris** dataset and the **K-Nearest Neighbors (KNN)**
algorithm.

## The pipeline

I followed the IPO framework from the project slides:

- **Input** - load the Iris dataset (150 samples, 3 classes, 4 features) and
  scale the features with `StandardScaler`.
- **Process** - split into 80% train / 20% test, then train a KNN classifier
  with K = 5.
- **Output** - check the results with a confusion matrix and the
  precision / recall / F1 scores.

## How to run

```bash
pip install -r requirements.txt
python iris_classification.py
```

## Results

The model got around **93% accuracy** on the test set. The confusion matrix
shows it classifies *setosa* perfectly and only mixes up a couple of
*versicolor* / *virginica* flowers, which makes sense because those two are the
hardest to tell apart.

Two images are saved when you run it:

- `confusion_matrix.png` - the confusion matrix for the final model
- `elbow_plot.png` - error rate for K from 1 to 20, used to pick a good K

## What I learned

- Why feature scaling matters for distance-based models like KNN
- How the choice of K affects overfitting vs underfitting
- That accuracy alone isn't enough - the confusion matrix and F1 score tell you
  a lot more about where the model is actually going wrong.
