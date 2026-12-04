"""
Modular Preprocessing Pipeline with strict leakage prevention for HyperBench AI.
"""
from typing import Tuple, List, Dict, Any, Optional
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.model_selection import StratifiedKFold, KFold, train_test_split
from app.config import settings

class TabularPreprocessor:
    """Handles feature imputation, encoding, scaling and train/val/test splitting."""

    def __init__(self, target_col: str, task_type: str, test_size: float = 0.20, random_state: int = 42):
        self.target_col = target_col
        self.task_type = task_type
        self.test_size = test_size
        self.random_state = random_state
        
        self.num_cols: List[str] = []
        self.cat_cols: List[str] = []
        self.feature_names_out: List[str] = []
        self.pipeline: Optional[ColumnTransformer] = None
        self.label_encoder: Optional[LabelEncoder] = None
        self.target_classes: List[str] = []

    def prepare_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Separates features and target, drops identifier columns if present."""
        df_clean = df.copy()
        
        # Drop obvious identifier or target-duplicate columns if present
        id_candidates = ["PassengerId", "passenger_id", "id", "ID", "Id", "Unnamed: 0", f"{self.target_col}_label", "diagnosis_label", "target_label"]
        for id_col in id_candidates:
            if id_col in df_clean.columns and id_col != self.target_col:
                df_clean.drop(columns=[id_col], inplace=True)

        if self.target_col not in df_clean.columns:
            raise ValueError(f"Target column '{self.target_col}' not present in dataframe.")

        # Drop rows where target is missing
        df_clean = df_clean.dropna(subset=[self.target_col])

        y_raw = df_clean[self.target_col]
        X_raw = df_clean.drop(columns=[self.target_col])

        # Detect numeric vs categorical
        self.num_cols = X_raw.select_dtypes(include=[np.number]).columns.tolist()
        self.cat_cols = X_raw.select_dtypes(exclude=[np.number]).columns.tolist()

        return X_raw, y_raw

    def build_transformer(self) -> ColumnTransformer:
        """Constructs an unfitted ColumnTransformer pipeline."""
        transformers = []

        if self.num_cols:
            num_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ])
            transformers.append(("num", num_pipe, self.num_cols))

        if self.cat_cols:
            cat_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
            ])
            transformers.append(("cat", cat_pipe, self.cat_cols))

        return ColumnTransformer(transformers=transformers, remainder="drop")

    def split_and_fit(
        self, X_raw: pd.DataFrame, y_raw: pd.Series
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
        """
        Splits data into train and test sets, encodes target, and fits transformers ONLY on train set.
        Returns (X_train, X_test, y_train, y_test, feature_names).
        """
        # Encode target for classification
        if self.task_type in ["binary", "multiclass"]:
            self.label_encoder = LabelEncoder()
            y = self.label_encoder.fit_transform(y_raw.astype(str))
            self.target_classes = [str(c) for c in self.label_encoder.classes_]
            stratify = y
        else:
            y = y_raw.to_numpy(dtype=np.float32)
            stratify = None

        X_train_df, X_test_df, y_train, y_test = train_test_split(
            X_raw, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=stratify
        )

        # Build & Fit ColumnTransformer on train only
        self.pipeline = self.build_transformer()
        X_train = self.pipeline.fit_transform(X_train_df)
        X_test = self.pipeline.transform(X_test_df)

        # Resolve output feature names
        feature_names = []
        if self.num_cols:
            feature_names.extend(self.num_cols)
        if self.cat_cols:
            encoder = self.pipeline.named_transformers_["cat"].named_steps["encoder"]
            cat_features = encoder.get_feature_names_out(self.cat_cols).tolist()
            feature_names.extend(cat_features)

        self.feature_names_out = feature_names
        return X_train, X_test, y_train, y_test, feature_names

    def transform_single_row(self, row_dict: Dict[str, Any]) -> np.ndarray:
        """Transforms a single feature dictionary for prediction."""
        if self.pipeline is None:
            raise ValueError("Preprocessor has not been fitted.")

        df_row = pd.DataFrame([row_dict])
        # Ensure all expected columns exist
        for col in self.num_cols:
            if col not in df_row.columns:
                df_row[col] = np.nan
            else:
                df_row[col] = pd.to_numeric(df_row[col], errors="coerce")

        for col in self.cat_cols:
            if col not in df_row.columns:
                df_row[col] = "missing"
            else:
                df_row[col] = str(df_row[col])

        return self.pipeline.transform(df_row)

    def get_cv_splitter(self, n_splits: int = 5):
        """Returns appropriate CV splitter ensuring zero fold leakage."""
        if self.task_type in ["binary", "multiclass"]:
            return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        else:
            return KFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
