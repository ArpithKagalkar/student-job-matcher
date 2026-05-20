
import os
import sys
import re
import html
import traceback
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, List, Any

import numpy as np
import pandas as pd
import joblib

from PyQt6.QtCore import Qt, QSize
from PyQt6.QtGui import QFont, QAction
from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QTextEdit,
    QPushButton,
    QMessageBox,
    QComboBox,
    QListWidget,
    QListWidgetItem,
    QStackedWidget,
    QFrame,
    QScrollArea,
    QSpacerItem,
    QSizePolicy,
    QGridLayout,
)


from preprocessing.base_text_preprocessor import BaseTextPreprocessor
from preprocessing.job_feature_engineer import JobFeatureEngineer
from vectorization.full_feature_vectorizer import FullFeatureVectorizer
from vectorization.embedding_reducer import EmbeddingReducer


ARTIFACTS_DIR = "artifacts"
DOMAIN_MODELS_DIR = os.path.join(ARTIFACTS_DIR, "domain_models")
PREPROCESSED_LIGHT_CSV = "preprocessed_data_light.csv"
PREPROCESSED_TFIDF_CSV = "preprocessed_data_tfidf.csv"
TOP_K = 10

THEME = {
    "bg": "#FFFFFF",            
    "surface": "#FFFFFF",
    "surface2": "#F8FAFC",      
    "border": "#E6EAF0",
    "text": "#0B1220",
    "muted": "#5B6778",
    "muted2": "#7A8799",

    "accent": "#2563EB",        
    "accent_hover": "#1D4ED8",
    "accent_soft": "#EAF2FF",   
    "line": "#D6E7FF",          
    "danger": "#DC2626",
}



def _l2_normalize_rows(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return X / norms


def _l2_normalize_vec(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = float(np.linalg.norm(x))
    n = max(n, eps)
    return x / n


def _safe_str(x) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and np.isnan(x):
        return ""
    return str(x)


def _boolish(x) -> str:
    s = _safe_str(x).strip().lower()
    if s in {"1", "true", "yes", "y"}:
        return "Yes"
    if s in {"0", "false", "no", "n"}:
        return "No"
    return _safe_str(x)


def _format_salary(row: pd.Series) -> str:
    mn = row.get("min_amount", None)
    mx = row.get("max_amount", None)
    cur = _safe_str(row.get("currency", "")).strip()
    interval = _safe_str(row.get("interval", "")).strip()

    def _is_nan(v):
        return v is None or (isinstance(v, float) and np.isnan(v))

    if _is_nan(mn) and _is_nan(mx):
        return ""

    try:
        mn_f = None if _is_nan(mn) else float(mn)
        mx_f = None if _is_nan(mx) else float(mx)
    except Exception:
        return f"{_safe_str(mn)}–{_safe_str(mx)} {cur} {interval}".strip()

    def fmt(v):
        if v is None:
            return ""
        if abs(v) >= 1000:
            return f"{v:,.0f}"
        return f"{v:.0f}"

    if mn_f is not None and mx_f is not None:
        out = f"{fmt(mn_f)}–{fmt(mx_f)}"
    elif mn_f is not None:
        out = f"from {fmt(mn_f)}"
    else:
        out = f"up to {fmt(mx_f)}"

    tail = " ".join([t for t in [cur, interval] if t])
    return f"{out} {tail}".strip()


def _pick_preprocessed_csv(vec_name: str) -> str:
    return PREPROCESSED_TFIDF_CSV if vec_name == "tfidf" else PREPROCESSED_LIGHT_CSV


def discover_vectorizers(artifacts_dir: str) -> List[str]:
    
    if not os.path.isdir(artifacts_dir):
        return []
    vecs = []
    for fn in os.listdir(artifacts_dir):
        if fn.startswith("embeddings_") and fn.endswith(".npy") and "_semantic_plus_domain" not in fn:
            mid = fn[len("embeddings_") : -len(".npy")]
            if mid:
                vecs.append(mid)
    return sorted(set(vecs))


def markdown_to_html(text: str) -> str:
    
    if not text:
        return ""

    text = html.escape(text)

    text = re.sub(r"^### (.*)$", r"<h3>\1</h3>", text, flags=re.MULTILINE)
    text = re.sub(r"^## (.*)$", r"<h2>\1</h2>", text, flags=re.MULTILINE)
    text = re.sub(r"^# (.*)$", r"<h1>\1</h1>", text, flags=re.MULTILINE)

    text = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*(.*?)\*", r"<i>\1</i>", text)

    lines = text.splitlines()
    out_lines = []
    in_ul = False
    for line in lines:
        m = re.match(r"^\s*-\s+(.*)$", line)
        if m:
            if not in_ul:
                out_lines.append("<ul>")
                in_ul = True
            out_lines.append(f"<li>{m.group(1)}</li>")
        else:
            if in_ul:
                out_lines.append("</ul>")
                in_ul = False
            out_lines.append(line)
    if in_ul:
        out_lines.append("</ul>")

    text = "\n".join(out_lines)

    text = text.replace("\n\n", "<br><br>")
    text = text.replace("\n", "<br>")

    text = f"""
    <div style="font-size:13px; line-height:1.45;">
        {text}
    </div>
    """
    return text



@dataclass
class LoadedResources:
    vec_name: str
    jobs_df: pd.DataFrame
    full_vec: FullFeatureVectorizer
    reducer: EmbeddingReducer
    X_jobs: np.ndarray
    X_jobs_norm: np.ndarray


class RetrievalEngine:

    def __init__(self, artifacts_dir: str = ARTIFACTS_DIR, domain_models_dir: str = DOMAIN_MODELS_DIR):
        self.artifacts_dir = artifacts_dir
        self.domain_models_dir = domain_models_dir
        self._cache: Dict[Tuple[str, str], LoadedResources] = {}
        self._domain_clf_cache: Dict[str, Any] = {}

        
        self.light_preprocessor = BaseTextPreprocessor(
            remove_stopwords=False,
            use_stemmer=False,
            use_lemmatizer=False,
        )
        self.tfidf_preprocessor = BaseTextPreprocessor(
            use_stemmer=False,
            use_lemmatizer=True,
        )
        self.fe_engineer = JobFeatureEngineer(self.tfidf_preprocessor)

    def _load_jobs_df(self, vec_name: str) -> pd.DataFrame:
        csv_path = _pick_preprocessed_csv(vec_name)
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f"Missing preprocessed CSV '{csv_path}'. "
                f"Expected '{PREPROCESSED_TFIDF_CSV}' for tfidf, otherwise '{PREPROCESSED_LIGHT_CSV}'."
            )
        return pd.read_csv(csv_path)

    def _load_cached_models(self, vec_name: str) -> Tuple[FullFeatureVectorizer, EmbeddingReducer]:
        full_vec_path = os.path.join(self.artifacts_dir, f"full_vec_{vec_name}.joblib")
        reducer_path = os.path.join(self.artifacts_dir, f"reducer_{vec_name}.joblib")
        if not os.path.exists(full_vec_path):
            raise FileNotFoundError(f"Missing cached vectorizer: {full_vec_path}")
        if not os.path.exists(reducer_path):
            raise FileNotFoundError(f"Missing cached reducer: {reducer_path}")
        return joblib.load(full_vec_path), joblib.load(reducer_path)

    def _load_embeddings(self, vec_name: str, emb_mode: str) -> np.ndarray:
        if emb_mode == "semantic_plus_domain":
            emb_path = os.path.join(self.artifacts_dir, f"embeddings_{vec_name}_semantic_plus_domain.npy")
        else:
            emb_path = os.path.join(self.artifacts_dir, f"embeddings_{vec_name}.npy")
        if not os.path.exists(emb_path):
            raise FileNotFoundError(f"Missing embeddings file: {emb_path}")
        return np.load(emb_path)

    def _discover_domain_classifier_path(self, vec_name: str) -> Optional[str]:
        
        d = self.domain_models_dir
        if not os.path.isdir(d):
            return None

        candidates = []
        for fn in os.listdir(d):
            low = fn.lower()
            if not (low.endswith(".joblib") or low.endswith(".pkl")):
                continue
            full = os.path.join(d, fn)
            if not os.path.isfile(full):
                continue
            candidates.append(fn)

        if not candidates:
            return None

        vec_low = vec_name.lower().strip()

        
        vec_matches = [fn for fn in candidates if vec_low and vec_low in fn.lower()]
        pool = vec_matches if vec_matches else candidates

        
        def score(fn: str) -> int:
            s = fn.lower()
            sc = 0
            if "domain" in s:
                sc += 10
            if "classifier" in s or "clf" in s:
                sc += 6
            if vec_low and vec_low in s:
                sc += 4
            return sc

        pool_sorted = sorted(pool, key=score, reverse=True)
        best = pool_sorted[0] if pool_sorted else None
        return os.path.join(d, best) if best else None

    def _load_domain_classifier(self, vec_name: str) -> Optional[Any]:
        if vec_name in self._domain_clf_cache:
            return self._domain_clf_cache[vec_name]

        path = self._discover_domain_classifier_path(vec_name)
        if not path or not os.path.exists(path):
            self._domain_clf_cache[vec_name] = None
            return None

        try:
            clf = joblib.load(path)
        except Exception:
           
            clf = None

        self._domain_clf_cache[vec_name] = clf
        return clf

    def has_domain_classifier(self, vec_name: str) -> bool:
        return self._load_domain_classifier(vec_name) is not None

    def _domain_features_from_classifier(
        self,
        clf: Any,
        x_sem: np.ndarray,
        extra_dim: int,
    ) -> np.ndarray:
        
        if extra_dim <= 0:
            return np.zeros((0,), dtype=np.float32)

        x_in = np.asarray(x_sem, dtype=np.float32).reshape(1, -1)

       
        try:
            if hasattr(clf, "predict_proba"):
                p = clf.predict_proba(x_in)
                p = np.asarray(p, dtype=np.float32).reshape(1, -1).squeeze(0)
                if p.shape[0] >= extra_dim:
                    return p[:extra_dim].astype(np.float32)
                return np.pad(p, (0, extra_dim - p.shape[0]), mode="constant").astype(np.float32)
        except Exception:
            pass

       
        try:
            if hasattr(clf, "decision_function"):
                s = clf.decision_function(x_in)
                s = np.asarray(s, dtype=np.float32).reshape(1, -1).squeeze(0)
                if s.shape[0] >= extra_dim:
                    return s[:extra_dim].astype(np.float32)
                return np.pad(s, (0, extra_dim - s.shape[0]), mode="constant").astype(np.float32)
        except Exception:
            pass

       
        try:
            if hasattr(clf, "predict"):
                y = clf.predict(x_in)
                y = np.asarray(y)
                
                if y.ndim >= 2:
                    v = np.asarray(y, dtype=np.float32).reshape(1, -1).squeeze(0)
                    if v.shape[0] >= extra_dim:
                        return v[:extra_dim].astype(np.float32)
                    return np.pad(v, (0, extra_dim - v.shape[0]), mode="constant").astype(np.float32)

               
                y0 = y.reshape(-1)[0]
                out = np.zeros((extra_dim,), dtype=np.float32)
                try:
                    idx = int(y0)
                    if 0 <= idx < extra_dim:
                        out[idx] = 1.0
                    return out
                except Exception:
                    return out
        except Exception:
            pass

        return np.zeros((extra_dim,), dtype=np.float32)

    def load(self, vec_name: str, emb_mode: str) -> LoadedResources:
        key = (vec_name, emb_mode)
        if key in self._cache:
            return self._cache[key]

        jobs_df = self._load_jobs_df(vec_name)
        full_vec, reducer = self._load_cached_models(vec_name)
        X_jobs = self._load_embeddings(vec_name, emb_mode)

        if X_jobs.ndim != 2:
            raise ValueError(f"Embeddings must be 2D, got shape {X_jobs.shape}")

        
        if len(jobs_df) != X_jobs.shape[0]:
            n = min(len(jobs_df), X_jobs.shape[0])
            jobs_df = jobs_df.iloc[:n].reset_index(drop=True)
            X_jobs = X_jobs[:n, :]

        X_jobs = X_jobs.astype(np.float32)
        X_jobs_norm = _l2_normalize_rows(X_jobs)

        res = LoadedResources(
            vec_name=vec_name,
            jobs_df=jobs_df,
            full_vec=full_vec,
            reducer=reducer,
            X_jobs=X_jobs,
            X_jobs_norm=X_jobs_norm,
        )
        self._cache[key] = res
        return res

    def embed_student(self, vec_name: str, emb_mode: str, resources: LoadedResources, student_text: str) -> np.ndarray:
        if not student_text or student_text.strip() == "":
            raise ValueError("Student description is empty.")

        if vec_name == "tfidf":
            self.fe_engineer.set_text_preprocessor(self.tfidf_preprocessor)
            self.fe_engineer.set_vocabulary_filter(None)
        else:
            self.fe_engineer.set_text_preprocessor(self.light_preprocessor)
            self.fe_engineer.set_vocabulary_filter(None)

        df_student = pd.DataFrame([{"title": "", "description": student_text, "main_text": student_text}])
        df_student_fe = self.fe_engineer.transform(df_student)
        if "main_text" not in df_student_fe.columns:
            df_student_fe["main_text"] = student_text

        X_dense = resources.full_vec.transform(df_student_fe)
        x_red = resources.reducer.transform(X_dense)

        job_dim = int(resources.X_jobs.shape[1])
        x_sem = np.asarray(x_red, dtype=np.float32).reshape(1, -1).squeeze(0)
        sem_dim = int(x_sem.shape[0])

        if emb_mode == "semantic_plus_domain":
            extra_dim = max(job_dim - sem_dim, 0)
            if extra_dim > 0:
                clf = self._load_domain_classifier(vec_name)
                if clf is not None:
                    dom = self._domain_features_from_classifier(clf, x_sem, extra_dim)
                else:
                    dom = np.zeros((extra_dim,), dtype=np.float32)
                stud = np.concatenate([x_sem, dom], axis=0)
            else:
                stud = x_sem
        else:
            stud = x_sem

        
        stud = np.asarray(stud, dtype=np.float32).reshape(1, -1)
        if stud.shape[1] < job_dim:
            stud = np.hstack([stud, np.zeros((1, job_dim - stud.shape[1]), dtype=np.float32)])
        elif stud.shape[1] > job_dim:
            stud = stud[:, :job_dim]

        return stud.squeeze(0)

    def search(self, vec_name: str, emb_mode: str, student_text: str, top_k: int = TOP_K) -> pd.DataFrame:
        res = self.load(vec_name, emb_mode)
        q = self.embed_student(vec_name, emb_mode, res, student_text)
        q = _l2_normalize_vec(q.astype(np.float32))

        scores = res.X_jobs_norm @ q
        top_k = min(max(int(top_k), 1), len(scores))

        idx = np.argpartition(-scores, top_k - 1)[:top_k]
        idx = idx[np.argsort(-scores[idx])]

        out = res.jobs_df.iloc[idx].copy()
        out.insert(0, "_score", scores[idx].astype(float))
        out.insert(0, "_rank", np.arange(1, len(out) + 1))
        out.insert(0, "_row_index", idx.astype(int))
        return out.reset_index(drop=True)



class Pill(QLabel):
    def __init__(self, text: str, kind: str = "neutral", parent=None):
        super().__init__(text, parent)
        self.setObjectName(f"pill_{kind}")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setContentsMargins(8, 3, 8, 3)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)


class ResultItemWidget(QWidget):
    
    def __init__(self, row: pd.Series, parent=None):
        super().__init__(parent)
        self.row = row

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(8)

        title = _safe_str(row.get("title", "")).strip() or "(No title)"
        rank = int(row.get("_rank", 0))
        score = float(row.get("_score", 0.0))

        title_lbl = QLabel(f"{rank}. {title}")
        title_lbl.setWordWrap(True)
        tf = QFont()
        tf.setPointSize(11)
        tf.setBold(True)
        title_lbl.setFont(tf)

        
        row2 = QHBoxLayout()
        row2.setSpacing(10)

        company = _safe_str(row.get("company", "")).strip()
        location = _safe_str(row.get("location", "")).strip()

        left2 = QLabel(" • ".join([x for x in [company, location] if x]))
        left2.setWordWrap(True)
        left2.setStyleSheet(f"color: {THEME['muted']};")

        right2 = QLabel(f"{score:.4f}")
        right2.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        right2.setStyleSheet(f"color: {THEME['muted2']}; font-weight: 600;")

        row2.addWidget(left2, stretch=1)
        
        source = _safe_str(row.get("source", "")).strip()
        job_type = _safe_str(row.get("job_type", "")).strip()
        remote = _boolish(row.get("is_remote", "")).strip()
        salary = _format_salary(row)
        date_posted = _safe_str(row.get("date_posted", "")).strip()

        pills: List[Tuple[str, str]] = []
        # if source:
        #     pills.append((f"Domain: {source}", "accent"))
        # if job_type:
        #     pills.append((job_type, "neutral"))
        # if remote:
        #     pills.append((f"Remote: {remote}", "neutral"))
        # if salary:
        #     pills.append((f"Salary: {salary}", "neutral"))
        # if date_posted:
        #     pills.append((f"Posted: {date_posted}", "neutral"))

        pills_grid = QGridLayout()
        pills_grid.setHorizontalSpacing(6)
        pills_grid.setVerticalSpacing(6)
        pills_grid.setContentsMargins(0, 0, 0, 0)

        col = 0
        row_i = 0
        max_cols = 3
        for text, kind in pills:
            pill = Pill(text, kind=kind)
            pills_grid.addWidget(pill, row_i, col)
            col += 1
            if col >= max_cols:
                col = 0
                row_i += 1

        root.addWidget(title_lbl)
        root.addLayout(row2)
        row3 = QHBoxLayout()
        row3.setSpacing(10)
        row3.addWidget(QLabel(_safe_str(row.get("description", ""))[0:300]))
        root.addLayout(row3)
        if pills:
            root.addLayout(pills_grid)


class SearchPage(QWidget):
    def __init__(self, vecs: List[str], parent=None):
        super().__init__(parent)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 18, 18, 18)
        outer.setSpacing(12)

        header_row = QHBoxLayout()
        header_row.setSpacing(10)

        header = QLabel("Job Retrieval")
        hf = QFont()
        hf.setPointSize(16)
        hf.setBold(True)
        header.setFont(hf)

        #header_row.addWidget(header)
        header_row.addStretch(1)

        hint = QLabel("Cached retrieval only. No training. Fast cosine search.")
        hint.setStyleSheet(f"color: {THEME['muted2']};")
        hint.setWordWrap(True)

        
        ctrl_card = QFrame()
        ctrl_card.setObjectName("ctrlCard")
        ctrl_layout = QHBoxLayout(ctrl_card)
        ctrl_layout.setContentsMargins(14, 10, 14, 10)
        ctrl_layout.setSpacing(12)

        self.vec_combo = QComboBox()
        self.vec_combo.addItems(vecs if vecs else ["(no embeddings found)"])
        self.vec_combo.setMinimumWidth(200)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["semantic_only", "semantic_plus_domain"])
        self.mode_combo.setMinimumWidth(220)

        self.search_btn = QPushButton("Search")
        self.search_btn.setFixedHeight(40)

        self.vec_combo.setFixedHeight(28)
        self.mode_combo.setFixedHeight(28)
        self.search_btn.setFixedHeight(30)

        ctrl_layout.addWidget(QLabel("Vectorizer"))
        ctrl_layout.addWidget(self.vec_combo)
        ctrl_layout.addSpacing(8)
        ctrl_layout.addWidget(QLabel("Embeddings"))
        ctrl_layout.addWidget(self.mode_combo)
        ctrl_layout.addStretch(1)
        ctrl_layout.addWidget(self.search_btn)

        
        self.student_text = QTextEdit()
        self.student_text.setPlaceholderText("Student description…")
        self.student_text.setFixedHeight(30) #110

       
        self.results_list = QListWidget()
        self.results_list.setSpacing(10)
        self.results_list.setStyleSheet("QListWidget::item { border: none; }")

        outer.addLayout(header_row)
        #outer.addWidget(hint)
        # line = QFrame()
        # line.setFrameShape(QFrame.Shape.HLine)
        # line.setFixedHeight(1)
        # line.setStyleSheet(f"background: {THEME['line']}; border: none;")
        #outer.addWidget(line)
        outer.addWidget(ctrl_card)
        #outer.addWidget(QLabel("Student description"))
        #lbl = QLabel("Student description")
        #lbl.setStyleSheet(f"color: {THEME['muted2']}; font-size: 12px; font-weight: 600;")
        #outer.addWidget(lbl)
        outer.addWidget(self.student_text)

        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setFixedHeight(1)
        line.setStyleSheet(f"background: {THEME['line']}; border: none;")
        outer.addWidget(line)

        #outer.addWidget(QLabel(f"Top {TOP_K} results"))
        #lbl2 = QLabel(f"Top {TOP_K} results")
        #lbl2.setStyleSheet(f"color: {THEME['muted2']}; font-size: 12px; font-weight: 600;")
        #outer.addWidget(lbl2)
        outer.addWidget(self.results_list, stretch=1)


class DetailPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 18, 18, 18)
        outer.setSpacing(10)

        top_row = QHBoxLayout()
        self.back_btn = QPushButton("← Back")
        self.back_btn.setFixedHeight(34)
        top_row.addWidget(self.back_btn)
        top_row.addStretch(1)

        self.title_lbl = QLabel("")
        tf = QFont()
        tf.setPointSize(14)
        tf.setBold(True)
        self.title_lbl.setFont(tf)
        self.title_lbl.setWordWrap(True)

        self.meta_lbl = QLabel("")
        self.meta_lbl.setWordWrap(True)
        self.meta_lbl.setStyleSheet(f"color: {THEME['muted']};")

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet(
            f"""
            QScrollArea {{
                border: none;
                background: {THEME['surface']};
            }}
            QScrollArea > QWidget > QWidget {{
                background: {THEME['surface']};
            }}
            """
        )

        content = QWidget()
        self.content_layout = QVBoxLayout(content)
        content.setStyleSheet(
            f"background: {THEME['surface']};"
        )
        self.content_layout.setContentsMargins(0, 0, 0, 0)
        self.content_layout.setSpacing(10)

        self.desc_lbl = QLabel("")
        self.desc_lbl.setWordWrap(True)
        self.desc_lbl.setTextFormat(Qt.TextFormat.RichText)
        self.desc_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.desc_lbl.setStyleSheet(
            f"""
            QLabel {{
                color: {THEME['text']};
                font-size: 13px;
                line-height: 1.45;
                background: transparent;
            }}
            """
        )

        self.extra_lbl = QLabel("")
        self.extra_lbl.setWordWrap(True)
        self.extra_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.extra_lbl.setStyleSheet(
            f"""
            QLabel {{
                color: {THEME['muted']};
                font-size: 12px;
                background: transparent;
            }}
            """
        )

        self.content_layout.addWidget(self.desc_lbl)
        self.content_layout.addWidget(self.extra_lbl)
        self.content_layout.addItem(QSpacerItem(20, 20, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding))

        scroll.setWidget(content)

        outer.addLayout(top_row)
        outer.addWidget(self.title_lbl)
        outer.addWidget(self.meta_lbl)
        outer.addWidget(self._divider())
        outer.addWidget(scroll, stretch=1)

    def _divider(self) -> QFrame:
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setStyleSheet(f"color: {THEME['border']};")
        return line

    def set_job(self, row: pd.Series):
        title = _safe_str(row.get("title", "")).strip() or "(No title)"
        company = _safe_str(row.get("company", "")).strip()
        location = _safe_str(row.get("location", "")).strip()
        source = _safe_str(row.get("source", "")).strip()
        job_type = _safe_str(row.get("job_type", "")).strip()
        date_posted = _safe_str(row.get("date_posted", "")).strip()
        salary = _format_salary(row)
        remote = _boolish(row.get("is_remote", "")).strip()
        score = float(row.get("_score", 0.0))

        self.title_lbl.setText(title)

        meta = []
        if company:
            meta.append(company)
        if location:
            meta.append(location)
        if source:
            meta.append(f"Domain: {source}")
        if job_type:
            meta.append(job_type)
        if remote:
            meta.append(f"Remote: {remote}")
        if date_posted:
            meta.append(f"Posted: {date_posted}")
        if salary:
            meta.append(f"Salary: {salary}")
        #meta.append(f"Score: {score:.4f}")
        self.meta_lbl.setText(" • ".join(meta))

        desc_raw = _safe_str(row.get("description", "")).strip()
        desc_html = markdown_to_html(desc_raw) if desc_raw else "<i>No description available</i>"
        self.desc_lbl.setText(desc_html)

        extras = []
        for k in [
            "site",
            "listing_type",
            "salary_source",
            "interval",
            "currency",
            "min_amount",
            "max_amount",
            "company_num_employees",
            "company_revenue",
            "company_description",
            "company_addresses",
            "job_index",
            "id",
        ]:
            if k in row.index:
                v = _safe_str(row.get(k)).strip()
                if v:
                    extras.append(f"{k}: {v}")

        self.extra_lbl.setText("\n".join(extras))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Job Retrieval")
        self.resize(980, 820)

        vecs = discover_vectorizers(ARTIFACTS_DIR)

        self.engine = RetrievalEngine(ARTIFACTS_DIR, DOMAIN_MODELS_DIR)
        self.current_results: Optional[pd.DataFrame] = None

        self.stack = QStackedWidget()
        self.search_page = SearchPage(vecs=vecs)
        self.detail_page = DetailPage()

        self.stack.addWidget(self.search_page)
        self.stack.addWidget(self.detail_page)
        self.setCentralWidget(self.stack)

        self.search_page.search_btn.clicked.connect(self.on_search)
        self.search_page.results_list.itemClicked.connect(self.on_result_clicked)
        self.detail_page.back_btn.clicked.connect(self.on_back)

        clear_action = QAction("Clear", self)
        clear_action.triggered.connect(self.on_clear)
        self.menuBar().addAction(clear_action)

        self.setStyleSheet(self._build_stylesheet())

    def _build_stylesheet(self) -> str:
        t = THEME
        return f"""
        QMainWindow {{
            background: {t['bg']};
        }}
        QLabel {{
            color: {t['text']};
        }}

        /* --- Top menu bar subtle --- */
        QMenuBar {{
            background: {t['bg']};
            color: {t['muted']};
        }}
        QMenuBar::item:selected {{
            background: {t['accent_soft']};
            border-radius: 8px;
        }}

        /* --- Control card: looks like a search engine bar container --- */
        QFrame#ctrlCard {{
            background: transparent;
            border: none;
            border-radius: 0px;
        }}

        /* --- Inputs: clean, modern, large radius --- */
        QTextEdit {{
            background: {t['surface']};
            border: 1px solid #94A3B8;   /* darker so you WILL see it */
            border-radius: 14px;
            padding: 10px 12px;
            color: {t['text']};
            font-size: 13px;
            min-height: 36px;
        }}
        QTextEdit:viewport  {{
            background: #FFFFFF;
        }}
        QTextEdit:focus {{
            border: 1px solid {t['accent']};
        }}

        QComboBox {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 12px;
            padding: 2px 8px;
            color: {t['text']};
            font-size: 12px;
            min-height: 26px;
        }}
        QComboBox:focus {{
            border: 1px solid {t['accent']};
        }}
        QComboBox::drop-down {{
            border: none;
            width: 28px;
        }}

        /* --- Buttons: modern pill --- */
        QPushButton {{
            background: {t['accent']};
            color: white;
            border: none;
            border-radius: 14px;
            padding: 6px 12px;
            font-weight: 600;
            min-height: 28px;
            font-size: 12px;
        }}
        QPushButton:hover {{
            background: {t['accent_hover']};
        }}

        /* --- Results list: flat, airy --- */
        QListWidget {{
            background: transparent;
            border: none;
            outline: none;
        }}
        QListWidget::item {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 18px;
            margin-bottom: 10px;
        }}
        QListWidget::item:selected {{
            border: 1px solid {t['accent']};
            background: {t['accent_soft']};
        }}

        /* Pills */
        QLabel#pill_neutral {{
            background: {t['surface2']};
            border: 1px solid {t['border']};
            color: {t['muted']};
            border-radius: 999px;
            font-size: 11px;
            padding: 1px 0px;
        }}
        QLabel#pill_accent {{
            background: {t['accent_soft']};
            border: 1px solid {t['accent']};
            color: {t['accent']};
            border-radius: 999px;
            font-size: 11px;
            font-weight: 600;
            padding: 1px 0px;
        }}

        /* Scroll area on detail page should stay white */
        QScrollArea {{
            border: none;
            background: {t['surface']};
        }}
        QScrollArea > QWidget > QWidget {{
            background: {t['surface']};
        }}
        """


    def _error(self, title: str, msg: str):
        box = QMessageBox(self)
        box.setWindowTitle(title)
        box.setText(msg)
        box.setIcon(QMessageBox.Icon.Critical)
        box.setStyleSheet(
            f"""
            QMessageBox {{
                background: {THEME['surface']};
                color: {THEME['text']};
                font-size: 12px;
            }}
            QLabel {{
                color: {THEME['text']};
            }}
            QPushButton {{
                background: {THEME['danger']};
                color: white;
                border-radius: 8px;
                padding: 6px 14px;
            }}
            QPushButton:hover {{
                background: #b91c1c;
            }}
            """
        )
        box.exec()

    def _info(self, title: str, msg: str):
        box = QMessageBox(self)
        box.setWindowTitle(title)
        box.setText(msg)
        box.setIcon(QMessageBox.Icon.Information)
        box.setStyleSheet(
            f"""
            QMessageBox {{
                background: {THEME['surface']};
                color: {THEME['text']};
                font-size: 12px;
            }}
            QLabel {{
                color: {THEME['text']};
            }}
            QPushButton {{
                background: {THEME['accent']};
                color: white;
                border-radius: 8px;
                padding: 6px 14px;
            }}
            QPushButton:hover {{
                background: {THEME['accent_hover']};
            }}
            """
        )
        box.exec()

    def on_clear(self):
        self.search_page.student_text.clear()
        self.search_page.results_list.clear()
        self.current_results = None
        self.stack.setCurrentWidget(self.search_page)

    def on_search(self):
        vec_name = self.search_page.vec_combo.currentText().strip()
        emb_mode = self.search_page.mode_combo.currentText().strip()
        student_text = self.search_page.student_text.toPlainText()

        if not vec_name or vec_name.startswith("("):
            self._error("No vectorizers found", f"No embeddings discovered in '{ARTIFACTS_DIR}'.")
            return

        try:
            df = self.engine.search(vec_name=vec_name, emb_mode=emb_mode, student_text=student_text, top_k=TOP_K)
        except Exception as e:
            tb = traceback.format_exc()
            self._error("Search failed", f"{e}\n\nDetails:\n{tb}")
            return

        self.current_results = df
        self.search_page.results_list.clear()

        
        if emb_mode == "semantic_plus_domain" and not self.engine.has_domain_classifier(vec_name):
            self._info(
                "semantic_plus_domain note",
                "No cached domain classifier was found for this vectorizer.\n"
                "The student vector will be padded with zeros for the domain dimensions.\n"
                "Retrieval remains fast and compatible.\n\n"
                f"Expected domain models under: {DOMAIN_MODELS_DIR}",
            )

        for i in range(len(df)):
            row = df.iloc[i]
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, int(row["_row_index"]))
            item.setSizeHint(QSize(10, 94))

            w = ResultItemWidget(row)
            self.search_page.results_list.addItem(item)
            self.search_page.results_list.setItemWidget(item, w)

    def on_result_clicked(self, item: QListWidgetItem):
        if self.current_results is None or self.current_results.empty:
            return

        list_row = self.search_page.results_list.row(item)
        if list_row < 0 or list_row >= len(self.current_results):
            return

        row = self.current_results.iloc[list_row]
        self.detail_page.set_job(row)
        self.stack.setCurrentWidget(self.detail_page)

    def on_back(self):
        self.stack.setCurrentWidget(self.search_page)


def main():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
