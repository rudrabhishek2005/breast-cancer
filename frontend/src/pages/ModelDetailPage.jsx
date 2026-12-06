import React, { useState, useEffect } from 'react';
import { useApp } from '../context/AppContext';
import { api } from '../api/client';
import { OptimizationHistoryChart } from '../components/OptimizationHistoryChart';
import { ParameterImportanceChart } from '../components/ParameterImportanceChart';
import { ConfusionMatrix } from '../components/ConfusionMatrix';
import { ResidualPlot } from '../components/ResidualPlot';
import { ModelCodeExportModal } from '../components/ModelCodeExportModal';
import {
  BrainCircuit,
  Sliders,
  Download,
  CheckCircle2,
  ArrowLeft,
  Sparkles,
  Zap,
  Clock,
  Layers,
  Code
} from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer
} from 'recharts';

export function ModelDetailPage() {
  const {
    selectedModelRunId,
    activeExperimentId,
    setActivePage,
    setSelectedModelRunId,
    addToast
  } = useApp();

  const [modelData, setModelData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [showExportModal, setShowExportModal] = useState(false);

  useEffect(() => {
    if (!selectedModelRunId) {
      setLoading(false);
      return;
    }

    setLoading(true);
    api.getModelDetails(selectedModelRunId)
      .then(data => {
        setModelData(data);
        setLoading(false);
      })
      .catch(err => {
        console.error('Error fetching model detail:', err);
        setLoading(false);
      });
  }, [selectedModelRunId]);

  if (loading) {
    return (
      <div className="p-16 text-center space-y-4">
        <div className="w-12 h-12 border-4 border-brand-500 border-t-transparent rounded-full animate-spin mx-auto" />
        <p className="text-sm font-medium text-slate-500">Loading model telemetry and SHAP explanations...</p>
      </div>
    );
  }

  if (!modelData) {
    return (
      <div className="p-16 text-center space-y-4 max-w-md mx-auto">
        <BrainCircuit className="w-12 h-12 text-slate-400 mx-auto" />
        <h3 className="text-lg font-bold text-slate-800 dark:text-slate-200">No Model Selected</h3>
        <p className="text-xs text-slate-500">
          Please select a model from the Leaderboard to inspect its deep-dive metrics.
        </p>
        <button
          onClick={() => setActivePage('comparison')}
          className="px-5 py-2.5 rounded-xl bg-green-700 hover:bg-green-800 text-white font-bold text-xs shadow-md transition-all"
        >
          Return to Leaderboard
        </button>
      </div>
    );
  }

  const {
    run_info,
    best_params,
    trials,
    optimization_history,
    parameter_importance,
    feature_importance,
    shap_summary,
    confusion_matrix,
    residual_points,
    task_type
  } = modelData;

  // Prepare feature importance chart data
  const featImpData = Object.entries(feature_importance || {}).map(([feature, score]) => ({
    feature,
    score: Math.round(score * 1000) / 10
  })).sort((a, b) => b.score - a.score).slice(0, 10);

  return (
    <div className="space-y-6 max-w-7xl mx-auto">
      {/* Top Header Card */}
      <div className="p-6 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <button
              onClick={() => setActivePage('comparison')}
              className="p-1.5 rounded-lg border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors"
              title="Back to Leaderboard"
            >
              <ArrowLeft className="w-4 h-4" />
            </button>
            <h1 className="text-2xl font-black text-slate-900 dark:text-white">
              {run_info.display_name}
            </h1>
            <span className="text-xs font-mono font-bold uppercase px-2 py-0.5 rounded bg-green-100 text-green-800 dark:bg-green-950/60 dark:text-green-300">
              {task_type}
            </span>
          </div>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Model Run ID: <span className="font-mono">{run_info.id}</span>
          </p>
        </div>

        {/* Action button */}
        <div className="flex items-center gap-3">
          <button
            onClick={() => setShowExportModal(true)}
            className="flex items-center gap-2 px-3.5 py-2 rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 text-slate-800 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-700 font-semibold text-xs shadow-sm transition-all"
          >
            <Code className="w-4 h-4 text-green-600" />
            <span>Deploy & API Snippet</span>
          </button>

          <a
            href={api.downloadModelUrl(run_info.id)}
            download
            className="flex items-center gap-2 px-4 py-2 rounded-xl bg-green-700 hover:bg-green-800 text-white font-bold text-xs shadow-md transition-all hover:scale-105"
          >
            <Download className="w-4 h-4" />
            <span>Download Model (.joblib)</span>
          </a>
        </div>
      </div>

      {/* Overview Stat Badges */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
        <div className="p-4 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm">
          <span className="text-[10px] text-slate-400 font-mono uppercase block">Tuned Score</span>
          <span className="text-xl font-extrabold text-slate-900 dark:text-white">{run_info.tuned_score?.toFixed(4)}</span>
        </div>
        <div className="p-4 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm">
          <span className="text-[10px] text-slate-400 font-mono uppercase block">Untuned Baseline</span>
          <span className="text-xl font-extrabold text-slate-500">{run_info.untuned_score?.toFixed(4) || 'N/A'}</span>
        </div>
        <div className="p-4 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm">
          <span className="text-[10px] text-slate-400 font-mono uppercase block">Tuning Gain</span>
          <span className="text-xl font-extrabold text-emerald-600 dark:text-emerald-400">+{run_info.tuning_gain_pct}%</span>
        </div>
        <div className="p-4 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm">
          <span className="text-[10px] text-slate-400 font-mono uppercase block">Inference Latency</span>
          <span className="text-xl font-extrabold text-slate-900 dark:text-white">{run_info.inference_latency_ms} ms</span>
        </div>
      </div>

      {/* Grid: Best Hyperparameters JSON Card + Optuna Convergence */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Best Hyperparameters */}
        <div className="p-5 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
              <Code className="w-4 h-4 text-brand-500" />
              <span>Optimal Hyperparameters (Optuna TPE)</span>
            </h3>
            <span className="text-[10px] font-mono text-emerald-500 font-semibold">Verified</span>
          </div>

          <pre className="p-4 rounded-xl bg-slate-950 text-brand-300 font-mono text-xs overflow-x-auto border border-slate-800 leading-relaxed max-h-64">
            {JSON.stringify(best_params, null, 2)}
          </pre>
        </div>

        {/* Optuna Convergence Curve */}
        <div className="p-5 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm">
          <OptimizationHistoryChart historyData={optimization_history} />
        </div>
      </div>

      {/* Grid: Optuna Parameter Importance + Diagnostic Visuals */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Parameter Importance */}
        <div className="p-5 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm">
          <ParameterImportanceChart importances={parameter_importance} />
        </div>

        {/* Task Specific Diagnostic */}
        <div className="p-5 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm">
          {task_type in ['binary', 'multiclass'] ? (
            <ConfusionMatrix matrixData={confusion_matrix} />
          ) : (
            <ResidualPlot residualPoints={residual_points} />
          )}
        </div>
      </div>

      {/* SHAP & Feature Importance Section */}
      <div className="p-6 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm space-y-6">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-base font-bold text-slate-900 dark:text-white flex items-center gap-2">
              <BrainCircuit className="w-5 h-5 text-brand-500" />
              <span>SHAP (Shapley Additive exPlanations) & Feature Importance</span>
            </h2>
            <p className="text-xs text-slate-500">
              Game-theoretic marginal feature contributions explaining model predictions
            </p>
          </div>
          <span className="text-xs font-mono text-slate-400">
            {shap_summary?.total_evaluated_samples || 40} samples evaluated
          </span>
        </div>

        {/* Feature Importance Bar Chart */}
        <div className="w-full h-64">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              layout="vertical"
              data={featImpData}
              margin={{ top: 5, right: 30, left: 40, bottom: 5 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#64748b" strokeOpacity={0.15} horizontal={false} />
              <XAxis type="number" tick={{ fill: '#94a3b8', fontSize: 10 }} unit="%" />
              <YAxis dataKey="feature" type="category" tick={{ fill: '#94a3b8', fontSize: 10 }} width={90} />
              <Tooltip
                formatter={(val) => [`${val}%`, 'Importance']}
                contentStyle={{
                  backgroundColor: '#0f172a',
                  borderColor: '#334155',
                  borderRadius: '0.75rem',
                  color: '#f8fafc',
                  fontSize: '11px'
                }}
              />
              <Bar dataKey="score" fill="#16a34a" radius={[0, 4, 4, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        {/* SHAP Summary Table */}
        {shap_summary?.top_features && (
          <div className="overflow-x-auto border border-slate-200 dark:border-slate-800 rounded-xl">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-800/50">
                  <th className="p-3 font-semibold text-slate-500">Feature</th>
                  <th className="p-3 font-semibold text-slate-500 text-center">Mean |SHAP Value|</th>
                  <th className="p-3 font-semibold text-slate-500 text-center">Predominant Direction</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800 font-mono">
                {shap_summary.top_features.map((item, idx) => (
                  <tr key={idx} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                    <td className="p-3 font-sans font-semibold text-slate-900 dark:text-white">
                      {item.feature}
                    </td>
                    <td className="p-3 text-center font-bold text-slate-700 dark:text-slate-300">
                      {item.importance}
                    </td>
                    <td className="p-3 text-center">
                      <span className={`px-2 py-0.5 rounded text-[11px] font-bold ${
                        item.direction === 'positive'
                          ? 'bg-emerald-100 text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-400'
                          : 'bg-rose-100 text-rose-700 dark:bg-rose-950/60 dark:text-rose-400'
                      }`}>
                        {item.direction === 'positive' ? '↑ Positive Driver' : '↓ Negative Driver'}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {showExportModal && (
        <ModelCodeExportModal
          modelRunId={run_info.id}
          onClose={() => setShowExportModal(false)}
          addToast={addToast}
        />
      )}
    </div>
  );
}
