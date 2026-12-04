"""
API routes for starting training, monitoring real-time progress via Server-Sent Events (SSE).
"""
import uuid
import json
import asyncio
import threading
from typing import Dict, List, Any, Optional
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.database import get_db, SessionLocal
from app.config import settings
from app.models_db import ExperimentRecord, ModelRunRecord, DatasetRecord
from app.schemas import StartTrainingRequest
from app.ml.models_registry import MODEL_METADATA
from app.ml.pipeline import ExperimentRunner

router = APIRouter(prefix="/api/training", tags=["training"])

# In-memory pub/sub message queues for active experiment runs
EXPERIMENT_EVENT_QUEUES: Dict[str, List[asyncio.Queue]] = {}
EXPERIMENT_LOGS: Dict[str, List[Dict[str, Any]]] = {}
EXPERIMENT_PROGRESS: Dict[str, Dict[str, Any]] = {}
GLOBAL_LOOP: Optional[asyncio.AbstractEventLoop] = None

def broadcast_event(experiment_id: str, event: Dict[str, Any]):
    """Thread-safe event broadcaster to all connected SSE clients and progress tracker."""
    if experiment_id not in EXPERIMENT_LOGS:
        EXPERIMENT_LOGS[experiment_id] = []
    EXPERIMENT_LOGS[experiment_id].append(event)

    # Track progress and current stage in memory
    if experiment_id not in EXPERIMENT_PROGRESS:
        EXPERIMENT_PROGRESS[experiment_id] = {"progress_pct": 5, "stage": "Initializing...", "logs": []}
    
    if "progress_pct" in event:
        EXPERIMENT_PROGRESS[experiment_id]["progress_pct"] = event["progress_pct"]
    if "message" in event:
        EXPERIMENT_PROGRESS[experiment_id]["stage"] = event["message"]
        EXPERIMENT_PROGRESS[experiment_id]["logs"].append(event["message"])
    if event.get("type") == "experiment_completed":
        EXPERIMENT_PROGRESS[experiment_id]["progress_pct"] = 100
        EXPERIMENT_PROGRESS[experiment_id]["stage"] = "Completed"

    queues = EXPERIMENT_EVENT_QUEUES.get(experiment_id, [])
    for q in queues:
        try:
            # If a global event loop is registered, dispatch thread-safely
            global GLOBAL_LOOP
            if GLOBAL_LOOP and not GLOBAL_LOOP.is_closed():
                GLOBAL_LOOP.call_soon_threadsafe(q.put_nowait, event)
            else:
                q.put_nowait(event)
        except Exception:
            pass


def run_pipeline_worker(experiment_id: str):
    """Background worker function executing the full ML experiment."""
    db = SessionLocal()
    try:
        def on_event(event_dict: Dict[str, Any]):
            broadcast_event(experiment_id, event_dict)

        runner = ExperimentRunner(experiment_id, db, event_callback=on_event)
        runner.run()
    finally:
        db.close()


@router.post("/start")
def start_experiment(req: StartTrainingRequest, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    """Initializes and kicks off background hyperparameter tuning benchmark."""
    dataset = db.query(DatasetRecord).filter(DatasetRecord.id == req.dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    experiment_id = f"exp_{uuid.uuid4().hex[:8]}"
    metric_target = req.metric_target
    if not metric_target:
        metric_target = "r2" if dataset.task_type == "regression" else "f1_macro"

    # Create Experiment DB Record
    exp_rec = ExperimentRecord(
        id=experiment_id,
        dataset_id=dataset.id,
        name=f"{dataset.name} Benchmark",
        task_type=dataset.task_type,
        metric_target=metric_target,
        n_trials=req.n_trials,
        cv_folds=req.cv_folds,
        status="pending"
    )
    db.add(exp_rec)

    # Create pending ModelRun records
    for model_name in req.selected_models:
        meta = MODEL_METADATA.get(model_name, {"display_name": model_name.title()})
        run_id = f"{experiment_id}_{model_name}"
        run_rec = ModelRunRecord(
            id=run_id,
            experiment_id=experiment_id,
            model_name=model_name,
            display_name=meta["display_name"],
            status="pending",
            primary_metric=metric_target
        )
        db.add(run_rec)

    db.commit()

    # Initialize in-memory queue
    EXPERIMENT_EVENT_QUEUES[experiment_id] = []
    EXPERIMENT_LOGS[experiment_id] = []

    # Run in background thread to avoid blocking server
    thread = threading.Thread(target=run_pipeline_worker, args=(experiment_id,), daemon=True)
    thread.start()

    return {
        "experiment_id": experiment_id,
        "dataset_name": dataset.name,
        "selected_models": req.selected_models,
        "n_trials": req.n_trials,
        "cv_folds": req.cv_folds,
        "metric_target": metric_target,
        "status": "pending"
    }


@router.get("/stream/{experiment_id}")
async def stream_training_progress(experiment_id: str):
    """Server-Sent Events (SSE) streaming endpoint for live logs and progress."""
    global GLOBAL_LOOP
    try:
        GLOBAL_LOOP = asyncio.get_running_loop()
    except Exception:
        pass

    queue = asyncio.Queue()
    if experiment_id not in EXPERIMENT_EVENT_QUEUES:
        EXPERIMENT_EVENT_QUEUES[experiment_id] = []
    EXPERIMENT_EVENT_QUEUES[experiment_id].append(queue)

    async def event_generator():
        # First send historical events if any
        history = EXPERIMENT_LOGS.get(experiment_id, [])
        for h in history:
            yield f"data: {json.dumps(h)}\n\n"

        try:
            while True:
                # Wait for next event
                event = await queue.get()
                yield f"data: {json.dumps(event)}\n\n"
                if event.get("type") in ["experiment_completed", "error"]:
                    break
        except asyncio.CancelledError:
            pass
        finally:
            if experiment_id in EXPERIMENT_EVENT_QUEUES and queue in EXPERIMENT_EVENT_QUEUES[experiment_id]:
                EXPERIMENT_EVENT_QUEUES[experiment_id].remove(queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


@router.get("/status/{experiment_id}")
def get_experiment_status(experiment_id: str, db: Session = Depends(get_db)):
    """Pollable endpoint for experiment status and live runs."""
    exp = db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")

    runs = db.query(ModelRunRecord).filter(ModelRunRecord.experiment_id == experiment_id).all()
    prog = EXPERIMENT_PROGRESS.get(experiment_id, {})

    # Calculate guaranteed progress
    if exp.status == 'completed':
        progress_pct = 100
        current_stage = "Benchmark Complete (100%)"
    elif exp.status == 'failed':
        progress_pct = prog.get("progress_pct", 0)
        current_stage = "Failed"
    else:
        # Calculate from completed runs if available
        completed_count = sum(1 for r in runs if r.status == 'completed')
        total_count = max(1, len(runs))
        calculated_pct = 10 + int((completed_count / total_count) * 75)
        progress_pct = max(prog.get("progress_pct", 10), calculated_pct)
        current_stage = prog.get("stage", f"Benchmarking ({completed_count}/{total_count} models completed)...")

    return {
        "experiment_id": exp.id,
        "dataset_id": exp.dataset_id,
        "status": exp.status,
        "progress_pct": progress_pct,
        "current_stage": current_stage,
        "best_model_name": exp.best_model_name,
        "best_score": exp.best_score,
        "summary": exp.summary_text,
        "logs": prog.get("logs", [])[-20:],
        "runs": [
            {
                "id": r.id,
                "model_name": r.model_name,
                "display_name": r.display_name,
                "status": r.status,
                "tuned_score": r.tuned_score,
                "untuned_score": r.untuned_score,
                "tuning_gain_pct": r.tuning_gain_pct,
                "train_time_sec": r.train_time_sec,
                "inference_latency_ms": r.inference_latency_ms
            }
            for r in runs
        ]
    }
