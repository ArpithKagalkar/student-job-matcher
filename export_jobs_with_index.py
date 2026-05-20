import numpy as np
import pandas as pd

E = np.load("embeddings_tfidf_semantic_plus_domain.npy")
jobs = pd.read_csv("preprocessed_data_tfidf.csv") 

print("Embeddings shape:", E.shape)
print("Jobs shape:", jobs.shape)
print("job_index min/max:", jobs["job_index"].min(), jobs["job_index"].max())

assert E.shape[0] == len(jobs), "Rows in embeddings and CSV do NOT match!"

assert set(jobs["job_index"]) == set(range(1, len(jobs) + 1)), "job_index is not 1..N"
