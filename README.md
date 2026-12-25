# AI and Data Science Lab

Selected college lab experiments in Python.

| File | Topic | Result |
|---|---|---|
| `search_bfs_dfs.py` | BFS and DFS on a small website graph | Traversal order for each method |
| `classification_decision_tree.py` | Decision tree on 59 hand-entered records | 100% on 12 test rows (see note) |
| `regression_over_underfitting.py` | Polynomial regression on synthetic data | Test RMSE: 6.04 (degree 1), 2.33 (degree 3), 2.79 (degree 15) |
| `kmeans_clustering.py` | K-Means on synthetic blobs | K=4, silhouette 0.849, ARI 1.0 |

## Note on the 100% accuracy
This is not evidence of a strong model. The data is a tiny hand-entered set in which the features rise and fall with the label, and the test set has only 12 rows. Accuracy stays at 100% even after removing `Performance_Score`.

## Run
`pip install numpy pandas matplotlib scikit-learn`, then `python <file>.py`.
