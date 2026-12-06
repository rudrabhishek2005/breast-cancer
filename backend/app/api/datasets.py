"""
API routes for Datasets and Automatic EDA for HyperBench AI.
"""
import os
import shutil
import uuid
import pandas as pd
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from sqlalchemy.orm import Session

from app.database import get_db
from app.config import settings
from app.models_db import DatasetRecord
from app.schemas import DatasetInfo, EDAResponse
from app.ml.datasets import BUILTIN_DATASETS, load_dataset_df, compute_automatic_eda
from app.ml.drift import analyze_dataset_drift

router = APIRouter(prefix="/api/datasets", tags=["datasets"])

def ensure_builtin_datasets_in_db(db: Session):
    """Syncs predefined datasets to the database and removes retired non-oncology built-ins."""
    # Remove any non-custom built-in datasets no longer in BUILTIN_DATASETS
    db.query(DatasetRecord).filter(
        DatasetRecord.is_custom == False,  # noqa: E712
        ~DatasetRecord.id.in_(list(BUILTIN_DATASETS.keys()))
    ).delete(synchronize_session=False)

    for d_id, meta in BUILTIN_DATASETS.items():
        existing = db.query(DatasetRecord).filter(DatasetRecord.id == d_id).first()
        if not existing:
            # Inspect shape
            try:
                df = pd.read_csv(meta["file_path"])
                n_rows, n_cols = df.shape
            except Exception:
                n_rows, n_cols = 0, 0

            rec = DatasetRecord(
                id=d_id,
                name=meta["name"],
                task_type=meta["task_type"],
                target_col=meta["target_col"],
                file_path=meta["file_path"],
                n_rows=n_rows,
                n_cols=n_cols,
                description=meta["description"],
                is_custom=False
            )
            db.add(rec)
    db.commit()


@router.get("", response_model=List[DatasetInfo])
def list_datasets(db: Session = Depends(get_db)):
    """Returns all available datasets (built-in + uploaded)."""
    ensure_builtin_datasets_in_db(db)
    records = db.query(DatasetRecord).order_by(DatasetRecord.is_custom.asc(), DatasetRecord.created_at.desc()).all()
    return [
        DatasetInfo(
            id=r.id,
            name=r.name,
            task_type=r.task_type,
            target_col=r.target_col,
            n_rows=r.n_rows,
            n_cols=r.n_cols,
            description=r.description or "",
            is_custom=r.is_custom,
            created_at=r.created_at
        )
        for r in records
    ]


@router.get("/{dataset_id}/eda", response_model=EDAResponse)
def get_dataset_eda(dataset_id: str, db: Session = Depends(get_db)):
    """Computes and returns automatic exploratory data analysis for a dataset."""
    ensure_builtin_datasets_in_db(db)
    rec = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Dataset not found")

    try:
        df, meta = load_dataset_df(dataset_id, rec.file_path)
        eda = compute_automatic_eda(df, rec.target_col, rec.task_type)
        
        info = DatasetInfo(
            id=rec.id,
            name=rec.name,
            task_type=rec.task_type,
            target_col=rec.target_col,
            n_rows=eda["shape"][0],
            n_cols=eda["shape"][1],
            description=rec.description or "",
            is_custom=rec.is_custom,
            created_at=rec.created_at
        )

        return EDAResponse(
            dataset_info=info,
            shape=eda["shape"],
            memory_usage_kb=eda["memory_usage_kb"],
            target_distribution=eda["target_distribution"],
            feature_statistics=eda["feature_statistics"],
            correlation_matrix=eda["correlation_matrix"],
            preview_rows=eda["preview_rows"],
            columns=eda["columns"],
            numerical_columns=eda["numerical_columns"],
            categorical_columns=eda["categorical_columns"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate EDA: {str(e)}")


@router.get("/{dataset_id}/drift")
def get_dataset_drift(dataset_id: str, db: Session = Depends(get_db)):
    """Computes Kolmogorov-Smirnov test and Population Stability Index (PSI) to detect distribution drift."""
    rec = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Dataset not found")

    try:
        drift_data = analyze_dataset_drift(dataset_id, rec.file_path)
        return drift_data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to analyze drift: {str(e)}")


@router.post("/upload", response_model=DatasetInfo)
async def upload_custom_dataset(
    file: UploadFile = File(...),
    name: str = Form(...),
    task_type: str = Form(...),
    target_col: str = Form(...),
    description: Optional[str] = Form(""),
    db: Session = Depends(get_db)
):
    """Allows users to upload custom CSV datasets and register them."""
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")

    unique_id = f"custom_{uuid.uuid4().hex[:8]}"
    save_path = settings.UPLOAD_DIR / f"{unique_id}_{file.filename}"

    with open(save_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        df = pd.read_csv(save_path)
    except Exception as e:
        if os.path.exists(save_path):
            os.remove(save_path)
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {str(e)}")

    if target_col not in df.columns:
        if os.path.exists(save_path):
            os.remove(save_path)
        raise HTTPException(status_code=400, detail=f"Target column '{target_col}' not found in CSV.")

    rec = DatasetRecord(
        id=unique_id,
        name=name,
        task_type=task_type,
        target_col=target_col,
        file_path=str(save_path),
        n_rows=df.shape[0],
        n_cols=df.shape[1],
        description=description or f"Custom dataset: {file.filename}",
        is_custom=True
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)

    return DatasetInfo(
        id=rec.id,
        name=rec.name,
        task_type=rec.task_type,
        target_col=rec.target_col,
        n_rows=rec.n_rows,
        n_cols=rec.n_cols,
        description=rec.description,
        is_custom=True,
        created_at=rec.created_at
    )
