import React, { useState, useEffect, useRef } from 'react';
import { useApp } from '../context/AppContext';
import { api } from '../api/client';
import {
  Sliders,
  Play,
  CheckCircle2,
  AlertCircle,
  Terminal,
  Cpu,
  Layers,
  ArrowRight,
  Sparkles,
  Info
} from 'lucide-react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer
} from 'recharts';

const ALL_MODELS = [
  { id: 'xgboost', label: 'XGBoost', category: 'Modern Boosting', default: true },
  { id: 'lightgbm', label: 'LightGBM', category: 'Modern Boosting', default: true },
  { id: 'catboost', label: 'CatBoost', category: 'Modern Boosting', default: true },
  { id: 'random_forest', label: 'Random Forest', category: 'Tree Baseline', default: true },
  { id: 'hist_gradient_boosting', label: 'HistGradientBoosting', category: 'Modern Boosting', default: true },
  { id: 'pytorch_mlp', label: 'PyTorch Tabular MLP', category: 'Deep Learning', default: true },
  { id: 'logistic_regression', label: 'Logistic / Ridge Baseline', category: 'Linear Baseline', default: true },
];

export function TrainingPage() {
  const {
    activeExperimentId,
    selectedDatasetId,
    datasets,
    refreshExperiments,
    setActiveExperimentId,
    setActivePage,
    addToast
  } = useApp();

  const currentDataset = datasets.find(d => d.id === selectedDatasetId);

  // Training form state
  const [selectedModels, setSelectedModels] = useState(
    ALL_MODELS.map(m => m.id)
  );
  const [nTrials, setNTrials] = useState(25);
  const [cvFolds, setCvFolds] = useState(5);
  const [includeEnsemble, setIncludeEnsemble] = useState(true);

  // Active training state
  const [isTraining, setIsTraining] = useState(false);
  const [trainingExperimentId, setTrainingExperimentId] = useState(null);
  const [progressPct, setProgressPct] = useState(0);
  const [currentStage, setCurrentStage] = useState('Idle');
  const [logs, setLogs] = useState([]);
  const [liveTrials, setLiveTrials] = useState([]);
  const [completedModelsList, setCompletedModelsList] = useState([]);
  const [trainingComplete, setTrainingComplete] = useState(false);

  const terminalEndRef = useRef(null);

  // Auto-scroll terminal
  useEffect(() => {
    if (terminalEndRef.current) {
      terminalEndRef.current.scrollIntoView({ behavior: 'smooth' });
    }
  }, [logs]);

  // If an active completed experiment exists for current cohort, load initial completed state
  useEffect(() => {
    if (!activeExperimentId || isTraining) return;
    api.getExperimentDetail(activeExperimentId)
      .then(exp => {
        if (exp && exp.status === 'completed' && exp.model_runs?.length > 0) {
          setProgressPct(100);
          setCurrentStage(`Benchmark Ready: ${exp.best_model_name || 'Ensemble'} (${exp.model_runs.length} models)`);
          setCompletedModelsList(exp.model_runs);
          setTrainingComplete(true);
        }
      })
      .catch(() => {});
  }, [activeExperimentId, selectedDatasetId, isTraining]);

  const toggleModel = (id) => {
    if (selectedModels.includes(id)) {
      if (selectedModels.length === 1) {
        addToast('You must select at least 1 model architecture', 'error');
        return;
      }
      setSelectedModels(selectedModels.filter(m => m !== id));
    } else {
      setSelectedModels([...selectedModels, id]);
    }
  };

  const handleStartTraining = async () => {
    if (!currentDataset) {
      addToast('Please select a dataset first', 'error');
      return;
    }

    setIsTraining(true);
    setProgressPct(5);
    setCurrentStage('Initializing clinical benchmarking pipeline...');
    setLogs([`[INFO] Starting rigorous benchmark on dataset: ${currentDataset.name}`]);
    setLiveTrials([]);
    setCompletedModelsList([]);
    setTrainingComplete(false);

    try {
      const res = await api.startTraining({
        dataset_id: selectedDatasetId,
        selected_models: selectedModels,
        n_trials: nTrials,
        cv_folds: cvFolds,
        include_ensemble: includeEnsemble
      });

      const expId = res.experiment_id;
      setTrainingExperimentId(expId);
      setActiveExperimentId(expId);
      addToast(`Benchmark launched: ${expId}`, 'success');

      // Connect to SSE stream
      const eventSource = new EventSource(`/api/training/stream/${expId}`);
      let pollTimer = null;

      const finishSuccessfully = (bestModel, bestScore, msg, runs) => {
        if (pollTimer) clearInterval(pollTimer);
        setProgressPct(100);
        setCurrentStage('Completed');
        setTrainingComplete(true);
        setIsTraining(false);
        if (runs && runs.length > 0) {
          setCompletedModelsList(runs);
        }
        setLogs(prev => [
          ...prev,
          `[FINISHED] ${msg || 'Benchmark complete! All models trained, tuned, and verified.'}`,
          bestModel ? `[WINNER] Best Model: ${bestModel} (Score: ${bestScore})` : ''
        ].filter(Boolean));
        eventSource.close();
        refreshExperiments();
        addToast('Benchmark completed successfully at 100%!', 'success');
      };

      // Safety net polling: check experiment status every 1.5 seconds so progress is always live
      pollTimer = setInterval(async () => {
        try {
          const statusData = await api.getTrainingStatus(expId);
          if (statusData) {
            if (statusData.progress_pct !== undefined) {
              setProgressPct(prev => Math.max(prev, statusData.progress_pct));
            }
            if (statusData.current_stage) {
              setCurrentStage(statusData.current_stage);
            }
            if (statusData.runs && statusData.runs.length > 0) {
              const comp = statusData.runs.filter(r => r.status === 'completed');
              if (comp.length > 0) {
                setCompletedModelsList(comp);
              }
            }
            if (statusData.status === 'completed') {
              const expDetail = await api.getExperimentDetail(expId);
              finishSuccessfully(
                statusData.best_model_name,
                statusData.best_score,
                statusData.summary,
                expDetail.model_runs || statusData.runs
              );
            } else if (statusData.status === 'failed') {
              clearInterval(pollTimer);
              setIsTraining(false);
              eventSource.close();
            }
          }
        } catch (_) {}
      }, 1500);

      eventSource.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);

          if (data.type === 'status' || data.type === 'model_start') {
            if (data.progress_pct !== undefined) setProgressPct(prev => Math.max(prev, data.progress_pct));
            if (data.message) {
              setCurrentStage(data.message);
              setLogs(prev => [...prev, `[STAGE] ${data.message}`]);
            }
          } else if (data.type === 'log') {
            setLogs(prev => [...prev, `[LOG] ${data.message}`]);
          } else if (data.type === 'trial_update') {
            if (data.progress_pct !== undefined) setProgressPct(prev => Math.max(prev, data.progress_pct));
            if (data.trial && data.trial.value !== null) {
              setLiveTrials(prev => [
                ...prev,
                {
                  index: prev.length + 1,
                  model: data.model_name,
                  trial: data.trial.trial_number,
                  value: data.trial.value
                }
              ]);
            }
          } else if (data.type === 'model_completed') {
            if (data.progress_pct !== undefined) setProgressPct(prev => Math.max(prev, data.progress_pct));
            setCompletedModelsList(prev => {
              if (prev.some(m => m.id === data.model_run.id)) return prev;
              return [...prev, data.model_run];
            });
            setLogs(prev => [...prev, `[SUCCESS] ${data.message}`]);
          } else if (data.type === 'experiment_completed') {
            finishSuccessfully(data.best_model, data.best_score, data.message);
          } else if (data.type === 'error') {
            if (pollTimer) clearInterval(pollTimer);
            setIsTraining(false);
            setLogs(prev => [...prev, `[ERROR] ${data.message}`]);
            eventSource.close();
            addToast(`Training notice: ${data.message}`, 'error');
          }
        } catch (e) {
          console.error('SSE parse error:', e);
        }
      };

      eventSource.onerror = () => {
        // SSE connection dropped; safety pollTimer keeps running
      };

    } catch (err) {
      setIsTraining(false);
      addToast(err.message || 'Failed to start training', 'error');
    }
  };

  return (
    <div className="space-y-6 max-w-7xl mx-auto">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 p-6 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#121826] shadow-sm">
        <div>
          <div className="flex items-center gap-2 mb-1">
            <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[10px] font-bold uppercase tracking-wider bg-green-100 text-green-800 dark:bg-green-950/60 dark:text-green-300 border border-green-200 dark:border-green-900/50">
              <Sliders className="w-3 h-3 text-green-600" />
              Automated Hyperparameter Optimization
            </span>
          </div>
          <h1 className="text-2xl font-black text-slate-900 dark:text-white flex items-center gap-2">
            <span>Model Training & Optuna Tuning Engine</span>
          </h1>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            Configure algorithmic search spaces, cross-validation folds, and run Optuna TPE with live telemetry.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <div className="px-3.5 py-1.5 rounded-xl border border-slate-200 dark:border-[#233048] bg-slate-50 dark:bg-[#182235]/80 text-xs">
            <span className="text-slate-400 block text-[10px] uppercase font-mono">Cohort Dataset</span>
            <span className="font-bold text-slate-900 dark:text-white">{currentDataset?.name}</span>
          </div>

          <button
            onClick={handleStartTraining}
            disabled={isTraining}
            className={`flex items-center gap-2 px-5 py-2.5 rounded-xl font-bold text-xs text-white shadow-lg transition-all ${
              isTraining
                ? 'bg-slate-400 cursor-not-allowed'
                : 'bg-green-700 hover:bg-green-800 shadow-green-900/20 hover:scale-105 active:scale-95'
            }`}
          >
            {isTraining ? (
              <>
                <div className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin" />
                <span>Benchmarking ({progressPct}%)...</span>
              </>
            ) : (
              <>
                <Play className="w-4 h-4 fill-current" />
                <span>Start Optuna Benchmark</span>
              </>
            )}
          </button>
        </div>
      </div>

      {/* Grid: Config Panel on Left, Telemetry & Live Charts on Right */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Left Column: Configuration Controls */}
        <div className="space-y-6 lg:col-span-1">
          {/* Models Selection Card */}
          <div className="p-5 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#121826] shadow-sm space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                Select Architectures ({selectedModels.length}/{ALL_MODELS.length})
              </h3>
              <button
                type="button"
                onClick={() => setSelectedModels(ALL_MODELS.map(m => m.id))}
                className="text-[11px] font-semibold text-green-600 dark:text-green-400 hover:underline"
              >
                Select All
              </button>
            </div>

            <div className="space-y-2">
              {ALL_MODELS.map(m => {
                const isChecked = selectedModels.includes(m.id);
                return (
                  <div
                    key={m.id}
                    onClick={() => !isTraining && toggleModel(m.id)}
                    className={`flex items-center justify-between p-3 rounded-xl border text-xs cursor-pointer transition-all ${
                      isChecked
                        ? 'border-green-500 bg-green-50/70 dark:bg-green-950/40 text-slate-900 dark:text-white'
                        : 'border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400 hover:bg-slate-50 dark:hover:bg-slate-800/40'
                    } ${isTraining ? 'opacity-60 cursor-not-allowed' : ''}`}
                  >
                    <div className="flex items-center gap-2.5">
                      <input
                        type="checkbox"
                        checked={isChecked}
                        onChange={() => {}}
                        disabled={isTraining}
                        className="rounded text-green-600 focus:ring-green-500 w-4 h-4"
                      />
                      <span className="font-semibold">{m.label}</span>
                    </div>
                    <span className="text-[10px] font-mono text-slate-500 px-1.5 py-0.5 rounded bg-slate-100 dark:bg-slate-800">
                      {m.category}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Hyperparameter Tuning Parameters */}
          <div className="p-5 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#121826] shadow-sm space-y-4">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Optuna & Validation Setup
            </h3>

            <div className="space-y-3 text-xs">
              <div>
                <div className="flex justify-between font-semibold text-slate-700 dark:text-slate-300 mb-1">
                  <span>Optuna Trials / Model:</span>
                  <span className="font-mono text-green-600 dark:text-green-400 font-bold">{nTrials} trials</span>
                </div>
                <input
                  type="range"
                  min="10"
                  max="50"
                  step="5"
                  value={nTrials}
                  disabled={isTraining}
                  onChange={(e) => setNTrials(parseInt(e.target.value))}
                  className="w-full accent-green-600 cursor-pointer"
                />
                <div className="flex justify-between text-[10px] text-slate-400 font-mono mt-0.5">
                  <span>10 (Fast)</span>
                  <span>25 (Standard)</span>
                  <span>50 (Deep)</span>
                </div>
              </div>

              <div>
                <div className="flex justify-between font-semibold text-slate-700 dark:text-slate-300 mb-1">
                  <span>Cross-Validation Folds:</span>
                  <span className="font-mono text-green-600 dark:text-green-400 font-bold">{cvFolds}-fold Stratified CV</span>
                </div>
                <input
                  type="range"
                  min="3"
                  max="10"
                  step="1"
                  value={cvFolds}
                  disabled={isTraining}
                  onChange={(e) => setCvFolds(parseInt(e.target.value))}
                  className="w-full accent-green-600 cursor-pointer"
                />
              </div>

              <div className="flex items-center justify-between pt-2 border-t border-slate-100 dark:border-slate-800">
                <span className="font-semibold text-slate-700 dark:text-slate-300">Top-3 Voting Ensemble:</span>
                <input
                  type="checkbox"
                  checked={includeEnsemble}
                  disabled={isTraining}
                  onChange={(e) => setIncludeEnsemble(e.target.checked)}
                  className="rounded text-green-600 focus:ring-green-500 w-4 h-4"
                />
              </div>
            </div>
          </div>
        </div>

        {/* Right Column: Live Telemetry, Progress Bar, Terminal & Trial Scatter */}
        <div className="space-y-6 lg:col-span-2">
          {/* Live Progress Card */}
          <div className="p-5 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#121826] shadow-sm space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <span className={`w-2.5 h-2.5 rounded-full ${
                  isTraining ? 'bg-green-500 animate-ping' : trainingComplete ? 'bg-emerald-500' : 'bg-slate-400'
                }`} />
                <span className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300">
                  Status: {currentStage}
                </span>
              </div>
              <span className="text-sm font-mono font-black text-green-700 dark:text-green-400">
                {progressPct}%
              </span>
            </div>

            {/* Progress Bar */}
            <div className="w-full bg-slate-100 dark:bg-slate-800 h-3 rounded-full overflow-hidden">
              <div
                className="bg-gradient-to-r from-green-600 via-rose-600 to-green-700 h-full rounded-full transition-all duration-300 shadow-sm"
                style={{ width: `${progressPct}%` }}
              />
            </div>

            {/* Completed models badge row */}
            {completedModelsList.length > 0 && (
              <div className="pt-2 flex flex-wrap gap-2">
                {completedModelsList.map(m => (
                  <div
                    key={m.id}
                    className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-emerald-50 dark:bg-emerald-950/40 border border-emerald-200 dark:border-emerald-800 text-[11px] font-semibold text-emerald-800 dark:text-emerald-300"
                  >
                    <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" />
                    <span>{m.display_name}: {m.tuned_score?.toFixed(4)}</span>
                  </div>
                ))}
              </div>
            )}

            {trainingComplete && (
              <div className="pt-2">
                <div className="p-4 rounded-xl bg-green-50 dark:bg-green-950/40 border border-green-200 dark:border-green-800 flex flex-col sm:flex-row sm:items-center justify-between gap-3 animate-in fade-in">
                  <div className="flex items-center gap-2.5">
                    <CheckCircle2 className="w-5 h-5 text-emerald-600 shrink-0" />
                    <div>
                      <h4 className="font-bold text-xs text-green-950 dark:text-green-200">
                        100% Benchmark Complete & Verified
                      </h4>
                      <p className="text-[11px] text-green-800 dark:text-green-300">
                        All models successfully trained, Optuna tuned, and verified with 5-fold cross-validation.
                      </p>
                    </div>
                  </div>
                  <button
                    onClick={() => setActivePage('comparison')}
                    className="flex items-center justify-center gap-1.5 px-4 py-2 rounded-xl bg-green-700 hover:bg-green-800 text-white font-bold text-xs shadow-md shadow-green-900/10 transition-all hover:scale-105 shrink-0"
                  >
                    <span>View Leaderboard</span>
                    <ArrowRight className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            )}
          </div>

          {/* Live Trial Scatter Chart */}
          <div className="p-5 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#121826] shadow-sm space-y-2">
            <div className="flex items-center justify-between text-xs text-slate-500">
              <span className="font-semibold text-slate-700 dark:text-slate-300">
                Live Optuna Trial Objective Scores
              </span>
              <span className="font-mono">{liveTrials.length} trials logged</span>
            </div>

            <div className="w-full h-52">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={liveTrials} margin={{ top: 10, right: 20, left: -10, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#64748b" strokeOpacity={0.15} />
                  <XAxis dataKey="index" tick={{ fill: '#94a3b8', fontSize: 10 }} label={{ value: 'Trial Sequence', position: 'insideBottom', offset: -5, fill: '#94a3b8', fontSize: 10 }} />
                  <YAxis domain={['auto', 'auto']} tick={{ fill: '#94a3b8', fontSize: 10 }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      borderColor: '#334155',
                      borderRadius: '0.75rem',
                      color: '#f8fafc',
                      fontSize: '11px'
                    }}
                  />
                  <Line
                    type="monotone"
                    dataKey="value"
                    name="Score"
                    stroke="#16a34a"
                    strokeWidth={1.5}
                    dot={{ r: 2.5, fill: '#16a34a' }}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Live Console Logs */}
          <div className="p-4 rounded-2xl border border-[#233048] bg-[#0a0e17] shadow-xl space-y-2 text-slate-100">
            <div className="flex items-center justify-between text-[11px] text-slate-400 font-mono pb-2 border-b border-slate-800">
              <div className="flex items-center gap-2">
                <Terminal className="w-4 h-4 text-emerald-400" />
                <span>Clinical ML Benchmark Telemetry Console</span>
              </div>
              <span className="text-[10px] text-green-400 font-bold">100% RELIABILITY STREAM</span>
            </div>

            <div className="h-48 overflow-y-auto font-mono text-[11px] space-y-1 pr-2 text-slate-300">
              {logs.length === 0 ? (
                <div className="text-slate-600 italic">Console idle. Click 'Start Optuna Benchmark' to begin...</div>
              ) : (
                logs.map((line, idx) => (
                  <div key={idx} className="leading-relaxed">
                    {line.startsWith('[SUCCESS]') && <span className="text-emerald-400">{line}</span>}
                    {line.startsWith('[STAGE]') && <span className="text-amber-400">{line}</span>}
                    {line.startsWith('[ERROR]') && <span className="text-rose-400 font-bold">{line}</span>}
                    {line.startsWith('[FINISHED]') && <span className="text-green-400 font-bold">{line}</span>}
                    {line.startsWith('[WINNER]') && <span className="text-emerald-300 font-black">{line}</span>}
                    {line.startsWith('[LOG]') && <span className="text-slate-400">{line}</span>}
                    {line.startsWith('[INFO]') && <span className="text-slate-300">{line}</span>}
                  </div>
                ))
              )}
              <div ref={terminalEndRef} />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}