from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import os
import joblib 
from custom_clustering.base_clusterer import BaseClusterer
from custom_clustering.dbscan_clusterer import DBSCANClusterer
from custom_clustering.kmeans_clusterer import KMeansClusterer
#from matching.student_job_matcher import StudentJobMatcher
from preprocessing.base_text_preprocessor import BaseTextPreprocessor
from preprocessing.job_feature_engineer import JobFeatureEngineer
from preprocessing.zipf_vocab_builder import ZipfVocabularyBuilder
from similarities.base_similarity import BaseSimilarity
from similarities.custom_cosine_similarity import CosineSimilarityStrategy
from similarities.custom_negative_euclidean_similarity import NegativeEuclideanSimilarity
from vectorization.bert_vectorizer import BertSentenceVectorizer
from vectorization.custom_vectorizer import CombinedTextVectorizer
from vectorization.embedding_reducer import EmbeddingReducer
from vectorization.full_feature_vectorizer import FullFeatureVectorizer, visualize_full_features
from vectorization.tfidf_vectorizer import TfidfSVDVectorizer
from vectorization.word2vec_vectorizer import Word2VecVectorizer
from visualization.pipeline_visualizer import PipelineVisualizer


class LightJobClusteringPipeline:
    def __init__(
        self,
        use_cached_preprocessing: bool = False,
        preprocessed_light_path: str = "preprocessed_data_light.csv",
        preprocessed_tfidf_path: str = "preprocessed_data_tfidf.csv",
        use_cached_models: bool = False,
        save_artifacts: bool = True,
        artifact_dir: str = "artifacts",
    ) -> None:
       
        self.use_cached_preprocessing = use_cached_preprocessing
        self.preprocessed_light_path = preprocessed_light_path
        self.preprocessed_tfidf_path = preprocessed_tfidf_path
        self.use_cached_models = use_cached_models
        self.save_artifacts = save_artifacts
        self.artifact_dir = artifact_dir

        os.makedirs(self.artifact_dir, exist_ok=True)

        
        self.light_preprocessor: BaseTextPreprocessor = BaseTextPreprocessor(
            remove_stopwords=False,
            use_stemmer=False,
            use_lemmatizer=False,
        )
        self.tfidf_preprocessor: BaseTextPreprocessor = BaseTextPreprocessor(
            use_stemmer=False,
            use_lemmatizer=True,
        )
        self.fe_engineer = JobFeatureEngineer(self.tfidf_preprocessor)

        # feature schema
        self.text_col = "main_text"
        self.numeric_cols = [
            "salary_log",
            "exp_min",
            "exp_max",
            "company_rating",
            "company_reviews_count",
            "vacancy_count",
        ]
        self.cat_cols = [
            "job_type",
            "job_level",
            "job_function",
            "company_industry",
            "is_remote",
        ]

        # text vectorizers
        tfidf_vec = TfidfSVDVectorizer(max_features=50000, n_components=200)
        w2v_vec = Word2VecVectorizer(size=200)
        bert_vec = BertSentenceVectorizer()

        self.text_vectorizers: Dict[str, object] = {
            "tfidf": tfidf_vec,
            "w2v": w2v_vec,
            "bert": bert_vec,
            "combo": CombinedTextVectorizer(
                [tfidf_vec, bert_vec],
                with_scaling=True,
                l2_normalize_output=True,
                verbose=True,
                pretrained=True,
            ),
        }

        # clustering algorithms
        self.clusterers: Dict[str, BaseClusterer] = {
            "dbscan": DBSCANClusterer(eps=3.0, min_samples=15),
            "kmeans": KMeansClusterer(n_clusters=4),
        }

        # similarity strategies
        self.default_similarity_strategy: BaseSimilarity = CosineSimilarityStrategy()
        self.similarity_strategies: Dict[str, BaseSimilarity] = {
            "cosine": self.default_similarity_strategy,
            "neg_euclid": NegativeEuclideanSimilarity(),
        }

        # fitted artefacts
        self.full_vectorizers: Dict[str, FullFeatureVectorizer] = {}
        self.reducers: Dict[str, EmbeddingReducer] = {}
        self.embeddings: Dict[str, np.ndarray] = {}
        self.cluster_labels: Dict[Tuple[str, str], np.ndarray] = {}

        self.jobs_df_fe: Optional[pd.DataFrame] = None
        self.jobs_df_fe_embed: Optional[pd.DataFrame] = None
        self.jobs_df_fe_tfidf: Optional[pd.DataFrame] = None

        self.jobs_df_fe_embed: Optional[pd.DataFrame] = None
        self.jobs_df_fe_tfidf: Optional[pd.DataFrame] = None
        self.jobs_df_per_vec: Dict[str, pd.DataFrame] = {}

    # internal helper

    def _debug_example_document(self, df_jobs: pd.DataFrame) -> None:
        example_doc = ""
        candidate_cols = ["title", "description"]
        for col in candidate_cols:
            if col in df_jobs.columns:
                col_series = df_jobs[col].dropna()
                col_series = col_series[col_series.astype(str).str.strip() != ""]
                if not col_series.empty:
                    example_doc = str(col_series.iloc[0])
                    break

        print("\nexample document through preprocessing")
        if example_doc == "":
            print("no non-empty document found")
        else:
            self.tfidf_preprocessor.debug_document(example_doc)
        print("===========================================================\n")


    def fit(self, df_jobs: pd.DataFrame) -> "LightJobClusteringPipeline":
        # defensive copy
        df_jobs = df_jobs.copy()

        #
        # either load CSVs or recompute
        #
        use_preprocessed_files = (
            self.use_cached_preprocessing
            and os.path.exists(self.preprocessed_light_path)
            and os.path.exists(self.preprocessed_tfidf_path)
        )

        if use_preprocessed_files:
            print("\nload preprocessed CSVs")
            df_fe_embed = pd.read_csv(self.preprocessed_light_path)
            df_fe_tfidf = pd.read_csv(self.preprocessed_tfidf_path)

            if self.text_col not in df_fe_embed.columns:
                raise ValueError(
                    f"{self.text_col} not found in {self.preprocessed_light_path}"
                )
            if self.text_col not in df_fe_tfidf.columns:
                raise ValueError(
                    f"{self.text_col} not found in {self.preprocessed_tfidf_path}"
                )

            self.jobs_df_fe_embed = df_fe_embed
            self.jobs_df_fe_tfidf = df_fe_tfidf

        else:
            #
            # first preprocessing
            #

            # create main text column where all actions are performed on
            # and print how long the documents are
            self.fe_engineer.set_text_preprocessor(self.light_preprocessor)
            self.fe_engineer.set_vocabulary_filter(None)
            df_tmp = self.fe_engineer.transform(df_jobs)
            try:
                texts_before = df_tmp[self.text_col].astype(str).tolist()
                _, lengths_before = PipelineVisualizer.get_token_stats_from_texts(
                    texts_before
                )
                print("\noriginal ducument length distribution:")
                PipelineVisualizer.plot_doc_length_hist(lengths_before)
            except Exception as e:
                print(f"[WARN] document - length statistics visualisation failed: {e}")

            # for tfidf calculate Zipf distribution and store tokens that can be 
            # filtered out
            try:
                zipf_builder = ZipfVocabularyBuilder(
                    preprocessor=self.tfidf_preprocessor,
                    top_n=5000,
                    lower_percent=0.01,
                    upper_percent=0.05,
                )
                zipf_info = zipf_builder.build_vocabulary(df_jobs)
                trimmed_vocab = zipf_info.get("vocabulary", set())
            except Exception as e:
                print(f"[WARN] zipf vocabulary building failed: {e}")
                trimmed_vocab = set()

            if trimmed_vocab:
                print(
                    f"using zipf vocabulary with {len(trimmed_vocab)} tokens."
                )
            else:
                print(
                    "no trimmed vocabulary available."
                )

            # light preprocessing for bert and word2vec
            # now literaly nothing lol
            print("\nbuild light feature set for bert / word2vec / combo")
            df_fe_embed = df_tmp.reset_index(drop=True)
            
            # slightly more strict preprocessing for tfidf
            #
            print("\nbuild more strinct preprocessing")
            self.fe_engineer.set_text_preprocessor(self.tfidf_preprocessor)
            if trimmed_vocab:
                self.fe_engineer.set_vocabulary_filter(trimmed_vocab)
            else:
                self.fe_engineer.set_vocabulary_filter(None)

            df_fe_tfidf = self.fe_engineer.transform(df_jobs)
            df_fe_tfidf = df_fe_tfidf.reset_index(drop=True)

            # second document length filter after tfidf preprocessing
            try:
                texts_final = df_fe_tfidf[self.text_col].astype(str).tolist()
                _, lengths_final = PipelineVisualizer.get_token_stats_from_texts(
                    texts_final
                )
                print(
                    "\ndocument length distribution (strict pipeline / before >= 25 filter):"
                )
                PipelineVisualizer.plot_doc_length_hist(lengths_final)

                lengths_final = np.asarray(lengths_final)
                mask_long_final = lengths_final >= 25
                removed_final = int((~mask_long_final).sum())
                print(
                    f"\nremoving {removed_final} documents with token length < 25 "
                    "for both pipelines...\n"
                )

                df_fe_tfidf = df_fe_tfidf.loc[mask_long_final].reset_index(drop=True)
                df_fe_embed = df_fe_embed.loc[mask_long_final].reset_index(drop=True)
            except Exception as e:
                print(f"[WARN] second document length filtering failed: {e}")

            # store on object
            self.jobs_df_fe_embed = df_fe_embed
            self.jobs_df_fe_tfidf = df_fe_tfidf

            if self.save_artifacts:
                df_fe_embed.to_csv(self.preprocessed_light_path, index=False)
                df_fe_tfidf.to_csv(self.preprocessed_tfidf_path, index=False)
                print(
                    f"Saved preprocessed data to '{self.preprocessed_light_path}' and "
                    f"'{self.preprocessed_tfidf_path}'."
                )

        
        self.jobs_df_fe = self.jobs_df_fe_embed

        # 
        # B) per vectorizer processing (vectoriser -> PCA -> clustering)
        #    with optional caching of models + embeddings + cluster labels
        # 
        for vec_name, text_vectorizer in self.text_vectorizers.items():
            print(f"\n=== Training pipeline for text vectorizer: {vec_name} ===")

            if vec_name == "tfidf":
                df_current = self.jobs_df_fe_tfidf
            else:
                df_current = self.jobs_df_fe_embed

            self.jobs_df_per_vec[vec_name] = df_current

            source_col = "source"
            if source_col in df_current.columns:
                sources = df_current[source_col].astype(str).to_numpy()

                sources_path = os.path.join(self.artifact_dir, f"sources_{vec_name}.npy")
                if self.save_artifacts:
                    np.save(sources_path, sources)
                    print(f"saved sources for '{vec_name}' -> {sources_path}")
            else:
                print(f"[WARN][{vec_name}] '{source_col}' column not found; cannot save sources.")

            full_vec_path = os.path.join(self.artifact_dir, f"full_vec_{vec_name}.joblib")
            reducer_path = os.path.join(self.artifact_dir, f"reducer_{vec_name}.joblib")
            emb_path = os.path.join(self.artifact_dir, f"embeddings_{vec_name}.npy")
            db_labels_path = os.path.join(
                self.artifact_dir, f"labels_dbscan_{vec_name}.npy"
            )
            km_labels_path = os.path.join(
                self.artifact_dir, f"labels_kmeans_{vec_name}.npy"
            )

            #
            # try to load cached models/embeddings/clusters
            #
            if (
                self.use_cached_models
                and os.path.exists(full_vec_path)
                and os.path.exists(reducer_path)
                and os.path.exists(emb_path)
            ):
                print(f"Loading cached FullFeatureVectorizer and reducer for '{vec_name}'")
                full_vec = joblib.load(full_vec_path)
                reducer = joblib.load(reducer_path)
                X_reduced = np.load(emb_path)

                if X_reduced.shape[0] != len(df_current):
                    raise ValueError(
                        f"[{vec_name}] Cached embeddings rows ({X_reduced.shape[0]}) "
                        f"!= df rows ({len(df_current)})"
                    )

                self.full_vectorizers[vec_name] = full_vec
                self.reducers[vec_name] = reducer
                self.embeddings[vec_name] = X_reduced

                # cached cluster labels
                if os.path.exists(db_labels_path) and os.path.exists(km_labels_path):
                    print(f"Loading cached cluster labels for '{vec_name}'")
                    db_labels = np.load(db_labels_path)
                    km_labels = np.load(km_labels_path)

                    if db_labels.shape[0] != len(df_current):
                        raise ValueError(
                            f"[{vec_name}] Cached DBSCAN labels rows ({db_labels.shape[0]}) "
                            f"!= df rows ({len(df_current)})"
                        )
                    if km_labels.shape[0] != len(df_current):
                        raise ValueError(
                            f"[{vec_name}] Cached KMeans labels rows ({km_labels.shape[0]}) "
                            f"!= df rows ({len(df_current)})"
                        )

                    self.cluster_labels[(vec_name, "dbscan")] = db_labels
                    self.cluster_labels[(vec_name, "kmeans")] = km_labels
                    df_current[f"cluster_dbscan_{vec_name}"] = db_labels
                    df_current[f"cluster_kmeans_{vec_name}"] = km_labels

                else:
                    # need to re-run clustering on loaded embeddings
                    print(f"No cached cluster labels found for '{vec_name}', clustering...")
                    dbscan_clusterer = self.clusterers["dbscan"]
                    db_labels = dbscan_clusterer.fit_predict(X_reduced)
                    self.cluster_labels[(vec_name, "dbscan")] = db_labels
                    df_current[f"cluster_dbscan_{vec_name}"] = db_labels

                    kmeans_clusterer = self.clusterers["kmeans"]
                    km_labels = kmeans_clusterer.fit_predict(X_reduced)
                    self.cluster_labels[(vec_name, "kmeans")] = km_labels
                    df_current[f"cluster_kmeans_{vec_name}"] = km_labels

                    if self.save_artifacts:
                        np.save(db_labels_path, db_labels)
                        np.save(km_labels_path, km_labels)

                # continue visualising ????
                continue  # skip training - go to next vec_name

            #
            # train from scratch
            #
            full_vec = FullFeatureVectorizer(
                text_column=self.text_col,
                text_vectorizer=text_vectorizer,
            )

            print(f"fitting FullFeatureVectorizer for '{vec_name}' (once)...")
            full_vec.fit(df_current)
            X_dense = full_vec.transform(df_current)

            if X_dense.shape[0] != len(df_current):
                raise ValueError(
                    f"[{vec_name}] vectorized matrix rows ({X_dense.shape[0]}) "
                    f"!= df rows ({len(df_current)})"
                )

            self.full_vectorizers[vec_name] = full_vec

            # visualise full feature space 
            try:
                for reduction_method in ["pca", "tsne", "umap"]:
                    visualize_full_features(
                        X_dense,
                        labels=df_current.get("source", df_current.get("title")),
                        method=reduction_method,
                    )
            except Exception as e:
                print(f"[WARN][{vec_name}] visualize_full_features failed: {e}")

            print(f"Fitting PCA reducer for '{vec_name}'...")
            reducer = EmbeddingReducer(n_components=200)
            reducer.fit(X_dense)
            X_reduced = reducer.transform(X_dense)

            if X_reduced.shape[0] != len(df_current):
                raise ValueError(
                    f"[{vec_name}] PCA matrix rows ({X_reduced.shape[0]}) "
                    f"!= df rows ({len(df_current)})"
                )

            self.reducers[vec_name] = reducer
            self.embeddings[vec_name] = X_reduced

            try:
                PipelineVisualizer.plot_pca_variance(reducer.pca)
            except Exception as e:
                print(f"[WARN][{vec_name}] plot_pca_variance failed: {e}")

            
            if self.save_artifacts:
                joblib.dump(full_vec, full_vec_path)
                joblib.dump(reducer, reducer_path)
                np.save(emb_path, X_reduced)
                print(
                    f"saved full_vec, reducer and embeddings for '{vec_name}' "
                    f"into '{self.artifact_dir}'."
                )

            
            print(f"clustering '{vec_name}' with DBSCAN...")
            dbscan_clusterer = self.clusterers["dbscan"]
            db_labels = dbscan_clusterer.fit_predict(X_reduced)
            self.cluster_labels[(vec_name, "dbscan")] = db_labels
            df_current[f"cluster_dbscan_{vec_name}"] = db_labels

            print(f"clustering '{vec_name}' with KMeans...")
            kmeans_clusterer = self.clusterers["kmeans"]
            km_labels = kmeans_clusterer.fit_predict(X_reduced)
            self.cluster_labels[(vec_name, "kmeans")] = km_labels
            df_current[f"cluster_kmeans_{vec_name}"] = km_labels

            if self.save_artifacts:
                np.save(db_labels_path, db_labels)
                np.save(km_labels_path, km_labels)

            # visualisations
            try:
                PipelineVisualizer.plot_clusters_2d(
                    X_reduced,
                    db_labels,
                    f"DBSCAN clusters in PCA space ({vec_name})",
                )
                PipelineVisualizer.plot_cluster_sizes(
                    db_labels, f"cluster sizes (DBSCAN, {vec_name})"
                )
                PipelineVisualizer.plot_k_distance(X_reduced, k=5)

                PipelineVisualizer.plot_clusters_2d(
                    X_reduced,
                    km_labels,
                    f"KMeans clusters in PCA space ({vec_name})",
                )
                PipelineVisualizer.plot_cluster_sizes(
                    km_labels, f"cluster sizes (KMeans, {vec_name})"
                )
            except Exception as e:
                print(f"[WARN][{vec_name}] cluster visualisation failed: {e}")

            # extended feature visualisations (by KMeans cluster for this vec)
            kmeans_col = f"cluster_kmeans_{vec_name}"
            try:
                PipelineVisualizer.plot_numeric_feature_cluster_heatmap(
                    df_current,
                    cluster_col=kmeans_col,
                    numeric_features=[
                        "salary_mid",
                        "exp_min",
                        "exp_max",
                        "company_rating",
                        "company_reviews_count",
                        "vacancy_count",
                    ],
                    title=f"numerical features - averages per KMeans cluster ({vec_name})",
                )

                PipelineVisualizer.plot_numeric_feature_boxplots_by_cluster(
                    df_current,
                    cluster_col=kmeans_col,
                    numeric_features=["salary_mid", "exp_min", "exp_max"],
                )

                PipelineVisualizer.plot_categorical_feature_by_cluster(
                    df_current,
                    cluster_col=kmeans_col,
                    cat_feature="job_function",
                    top_n=8,
                    normalize=True,
                )

                PipelineVisualizer.plot_categorical_feature_by_cluster(
                    df_current,
                    cluster_col=kmeans_col,
                    cat_feature="job_level",
                    top_n=6,
                    normalize=True,
                )
            except Exception as e:
                print(f"[WARN][{vec_name}] Extended feature visualisation failed: {e}")

        # keep the LIGHT engineered + clustered frame as default
        self.jobs_df_fe = self.jobs_df_fe_embed
        return self

    def get_cluster_composition(
        self,
        vectorizer_name: str = "tfidf",
        clusterer_name: str = "kmeans",
        source_col: str = "source",
    ) -> pd.DataFrame:
        
        if self.jobs_df_fe is None:
            raise RuntimeError("pipeline has not called fit() yet")

        df = self.jobs_df_fe
        cluster_col = f"cluster_{clusterer_name}_{vectorizer_name}"

        if cluster_col not in df.columns:
            raise ValueError(
                f"Column '{cluster_col}' not found. "
                f"Available cluster columns: "
                f"{[c for c in df.columns if c.startswith('cluster_')]}"
            )
        if source_col not in df.columns:
            raise ValueError(
                f"Source column '{source_col}' not found in jobs_df_fe. "
                f"Available columns: {list(df.columns)}"
            )

        comp = pd.crosstab(df[cluster_col], df[source_col])
        comp["total"] = comp.sum(axis=1)
        comp = comp.sort_values("total", ascending=False)
        return comp
