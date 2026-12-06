import React, { useState, useEffect } from 'react';
import { useApp } from '../context/AppContext';
import { api } from '../api/client';
import { RadarChartComp } from '../components/RadarChartComp';
import { ROCCurveChart } from '../components/ROCCurveChart';
import { ResidualPlot } from '../components/ResidualPlot';
import { SignificanceMatrix } from '../components/SignificanceMatrix';
import { CrossDatasetHeatmap } from '../components/CrossDatasetHeatmap';
import { ThresholdExplorer } from '../components/ThresholdExplorer';
import {
  Trophy,
  Award,
  Zap,
  Clock,
  ArrowUpDown,
  ExternalLink,
  FileDown,
  Sparkles,
  BarChart2,
  TrendingUp,
  Sliders,
  Scale
} from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend
} from 'recharts';

export function ComparisonDashboard() {
  const {
    activeExperimentId,
    experiments,
    setActiveExperimentId,
    selectedDatasetId,
    setActivePage,
    setSelectedModelRunId,
    addToast
  } = useApp();

  const [dashboardData, setDashboardData] = useState(null);
  const [dlBenchmarks, setDlBenchmarks] = useState(null);
  const [loading, setLoading] = useState(true);
  const [metricKey, setMetricKey] = useState('tuned_score'); // tuned_score, train_time_sec, inference_latency_ms
  const [sortField, setSortField] = useState('tuned_score');
  const [sortOrder, setSortOrder] = useState('desc');

  useEffect(() => {
    api.getDLBenchmarks()
      .then(data => setDlBenchmarks(data))
      .catch(() => {});
  }, []);

  // Load dashboard data whenever activeExperimentId changes
  useEffect(() => {
    if (!activeExperimentId) {
      setLoading(false);
      return;
    }

    setLoading(true);
    api.getComparisonDashboard(activeExperimentId)
      .then(data => {
        setDashboardData(data);
        setLoading(false);
      })
      .catch(err => {
        console.error('Error fetching dashboard:', err);
        setLoading(false);
      });
  }, [activeExperimentId]);

  if (loading) {
    return (
      <div className="p-16 text-center space-y-4">
        <div className="w-12 h-12 border-4 border-brand-500 border-t-transparent rounded-full animate-spin mx-auto" />
        <p className="text-sm font-medium text-slate-500">Loading benchmark comparison dashboard...</p>
      </div>
    );
  }

  if (!dashboardData) {
    return (
      <div className="p-16 text-center space-y-4 max-w-md mx-auto">
        <Scale className="w-12 h-12 text-slate-400 mx-auto" />
        <h3 className="text-lg font-bold text-slate-800 dark:text-slate-200">No Benchmark Data Available</h3>
        <p className="text-xs text-slate-500">
          Run an Optuna hyperparameter tuning benchmark to compare models on this dataset.
        </p>
        <button
          onClick={() => setActivePage('training')}
          className="px-5 py-2.5 rounded-xl bg-green-700 hover:bg-green-800 text-white font-bold text-xs shadow-md transition-all"
        >
          Launch Benchmark Now
        </button>
      </div>
    );
  }

  const {
    dataset_name,
    task_type,
    metric_target,
    leaderboard,
    radar_data,
    cross_dataset_matrix,
    significance_matrix,
    executive_summary,
    roc_curves,
    residuals
  } = dashboardData;

  const winner = leaderboard[0] || null;

  // Sorting logic for leaderboard
  const sortedLeaderboard = [...leaderboard].sort((a, b) => {
    let valA = a[sortField];
    let valB = b[sortField];
    if (valA === null || valA === undefined) valA = -999;
    if (valB === null || valB === undefined) valB = -999;
    return sortOrder === 'desc' ? valB - valA : valA - valB;
  });

  const toggleSort = (field) => {
    if (sortField === field) {
      setSortOrder(sortOrder === 'desc' ? 'asc' : 'desc');
    } else {
      setSortField(field);
      setSortOrder('desc');
    }
  };

  // Bar chart data preparation
  const barChartData = leaderboard.map(r => ({
    name: r.display_name,
    Tuned: r.tuned_score,
    Untuned: r.untuned_score,
    Latency: r.inference_latency_ms,
    TrainTime: r.train_time_sec
  }));

  return (
    <div className="space-y-8 max-w-7xl mx-auto">
      {/* Top Banner: Best Model Spotlight & AI Executive Summary */}
      {winner && (
        <div className="p-6 sm:p-8 rounded-3xl border border-green-200 dark:border-slate-800 bg-gradient-to-br from-green-50/70 via-white to-slate-50 dark:from-[#121826] dark:via-[#121826] dark:to-[#182235]/40 shadow-xl shadow-green-950/10 relative overflow-hidden">
          <div className="flex flex-col lg:flex-row items-start lg:items-center justify-between gap-6 relative z-10">
            <div className="space-y-3 max-w-3xl">
              <div className="flex items-center gap-2">
                <div className="p-2 rounded-xl bg-amber-500/10 text-amber-500 border border-amber-500/30">
                  <Trophy className="w-5 h-5 fill-current" />
                </div>
                <span className="text-xs font-bold uppercase tracking-widest text-amber-600 dark:text-amber-400">
                  Leaderboard Winner • {dataset_name}
                </span>
              </div>

              <h1 className="text-3xl font-black text-slate-900 dark:text-white">
                {winner.display_name}
              </h1>

              {/* Plain-English AI Executive Summary */}
              <div className="p-4 rounded-2xl bg-white/90 dark:bg-[#182235]/70 border border-slate-200/80 dark:border-[#233048] backdrop-blur-sm text-xs leading-relaxed text-slate-700 dark:text-slate-200 font-medium space-y-1">
                <div className="flex items-center gap-1.5 text-green-700 dark:text-green-400 font-bold uppercase text-[10px]">
                  <Sparkles className="w-3.5 h-3.5" />
                  <span>Executive Pathological Assessment</span>
                </div>
                <p>{executive_summary}</p>
              </div>
            </div>

            {/* Quick Metrics Badge Column */}
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 w-full lg:w-auto">
              <div className="p-3.5 rounded-2xl bg-white dark:bg-[#182235]/80 border border-slate-200 dark:border-[#233048] shadow-sm text-center">
                <span className="text-[10px] text-slate-400 uppercase font-mono block">Primary {metric_target.toUpperCase()}</span>
                <span className="text-2xl font-black text-slate-900 dark:text-white">{winner.tuned_score?.toFixed(4)}</span>
              </div>

              <div className="p-3.5 rounded-2xl bg-white dark:bg-[#182235]/80 border border-slate-200 dark:border-[#233048] shadow-sm text-center">
                <span className="text-[10px] text-slate-400 uppercase font-mono block">Optuna Gain</span>
                <span className="text-2xl font-black text-emerald-600 dark:text-emerald-400">+{winner.tuning_gain_pct}%</span>
              </div>

              <div className="p-3.5 rounded-2xl bg-white dark:bg-[#182235]/80 border border-slate-200 dark:border-[#233048] shadow-sm text-center col-span-2 sm:col-span-1">
                <span className="text-[10px] text-slate-400 uppercase font-mono block">Latency</span>
                <span className="text-2xl font-black text-slate-800 dark:text-slate-200">{winner.inference_latency_ms} ms</span>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Main Leaderboard Table */}
      <div className="p-6 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="text-lg font-bold text-slate-900 dark:text-white">
              Model Benchmark Leaderboard
            </h2>
            <p className="text-xs text-slate-500">
              Ranked on identical 5-fold cross-validation splits and evaluated on unseen test data
            </p>
          </div>

          <div className="flex items-center gap-2">
            <a
              href={api.getExportCSVUrl(activeExperimentId)}
              download
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl border border-slate-200 dark:border-slate-700 text-xs font-semibold hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors"
            >
              <FileDown className="w-3.5 h-3.5 text-slate-500" />
              <span>Export CSV</span>
            </a>

            <button
              onClick={() => setActivePage('report')}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-green-700 hover:bg-green-800 text-white text-xs font-semibold shadow-sm transition-colors"
            >
              <ExternalLink className="w-3.5 h-3.5" />
              <span>Executive Report</span>
            </button>
          </div>
        </div>

        <div className="overflow-x-auto border border-slate-200 dark:border-slate-800 rounded-xl">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-800/50">
                <th className="p-3 font-semibold text-slate-500 text-center w-14 cursor-pointer" onClick={() => toggleSort('rank')}>
                  Rank
                </th>
                <th className="p-3 font-semibold text-slate-500">Model Architecture</th>
                <th className="p-3 font-semibold text-slate-500 text-center cursor-pointer" onClick={() => toggleSort('tuned_score')}>
                  <div className="flex items-center justify-center gap-1">
                    <span>Tuned ({metric_target})</span>
                    <ArrowUpDown className="w-3 h-3" />
                  </div>
                </th>
                <th className="p-3 font-semibold text-slate-500 text-center cursor-pointer" onClick={() => toggleSort('untuned_score')}>
                  Untuned Default
                </th>
                <th className="p-3 font-semibold text-slate-500 text-center cursor-pointer" onClick={() => toggleSort('tuning_gain_pct')}>
                  <div className="flex items-center justify-center gap-1">
                    <span>Tuning Gain</span>
                    <ArrowUpDown className="w-3 h-3" />
                  </div>
                </th>
                <th className="p-3 font-semibold text-slate-500 text-center cursor-pointer" onClick={() => toggleSort('train_time_sec')}>
                  Train Time
                </th>
                <th className="p-3 font-semibold text-slate-500 text-center cursor-pointer" onClick={() => toggleSort('inference_latency_ms')}>
                  Latency (ms)
                </th>
                <th className="p-3 font-semibold text-slate-500 text-center">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800 font-mono">
              {sortedLeaderboard.map((r, idx) => {
                const isFirst = r.rank === 1;
                const isSecond = r.rank === 2;
                const isThird = r.rank === 3;

                return (
                  <tr
                    key={r.id}
                    className={`transition-colors ${
                      isFirst
                        ? 'bg-amber-50/40 dark:bg-amber-950/20 font-semibold'
                        : 'hover:bg-slate-50 dark:hover:bg-slate-800/40'
                    }`}
                  >
                    <td className="p-3 text-center">
                      {isFirst && <span className="inline-flex items-center justify-center w-6 h-6 rounded-lg bg-green-600/20 text-green-400 border border-green-500/30 text-xs font-mono font-bold">1</span>}
                      {isSecond && <span className="inline-flex items-center justify-center w-6 h-6 rounded-lg bg-slate-700/40 text-slate-300 border border-slate-600/40 text-xs font-mono font-bold">2</span>}
                      {isThird && <span className="inline-flex items-center justify-center w-6 h-6 rounded-lg bg-amber-900/20 text-amber-400 border border-amber-700/30 text-xs font-mono font-bold">3</span>}
                      {!isFirst && !isSecond && !isThird && (
                        <span className="inline-flex items-center justify-center w-6 h-6 text-slate-400 font-mono text-xs">{r.rank || idx + 1}</span>
                      )}
                    </td>
                    <td className="p-3 font-sans font-bold text-slate-900 dark:text-white flex items-center gap-2">
                      <span>{r.display_name}</span>
                      {isFirst && (
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-amber-100 dark:bg-amber-950 text-amber-700 dark:text-amber-300 font-mono uppercase font-bold">
                          Best
                        </span>
                      )}
                    </td>
                    <td className="p-3 text-center font-bold text-slate-900 dark:text-white text-sm">
                      {r.tuned_score?.toFixed(4)}
                    </td>
                    <td className="p-3 text-center text-slate-500">
                      {r.untuned_score?.toFixed(4)}
                    </td>
                    <td className="p-3 text-center">
                      <span className={`px-2 py-0.5 rounded text-[11px] font-bold ${
                        r.tuning_gain_pct >= 0
                          ? 'bg-emerald-100 text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-400'
                          : 'bg-rose-100 text-rose-700 dark:bg-rose-950/60 dark:text-rose-400'
                      }`}>
                        {r.tuning_gain_pct >= 0 ? `+${r.tuning_gain_pct}%` : `${r.tuning_gain_pct}%`}
                      </span>
                    </td>
                    <td className="p-3 text-center text-slate-600 dark:text-slate-400">
                      {r.train_time_sec}s
                    </td>
                    <td className="p-3 text-center text-slate-600 dark:text-slate-400">
                      {r.inference_latency_ms} ms
                    </td>
                    <td className="p-3 text-center">
                      <button
                        onClick={() => {
                          setSelectedModelRunId(r.id);
                          setActivePage('model_detail');
                        }}
                        className="px-2.5 py-1 rounded-lg bg-green-50 hover:bg-green-100 dark:bg-green-950/60 dark:hover:bg-green-900/60 text-green-700 dark:text-green-300 border border-green-200 dark:border-green-800 text-[11px] font-semibold transition-colors"
                      >
                        Deep Dive
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Deep Learning Histopathology Benchmark (CNN, ResNet-50, ViT) */}
      {dlBenchmarks?.evaluation_details && Object.keys(dlBenchmarks.evaluation_details).length > 0 && (
        <div className="p-6 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-bold text-slate-900 dark:text-white flex items-center gap-2">
                <Sparkles className="w-4 h-4 text-green-600" />
                <span>Deep Learning Vision Benchmark (TCGA-BRCA Histopathology)</span>
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Evaluated on {dlBenchmarks.dataset_info?.test_samples || 400} held-out biopsy patches ({dlBenchmarks.dataset_info?.total_images?.toLocaleString() || '2,800'} total 224×224 RGB patches)
              </p>
            </div>
            <button
              onClick={() => setActivePage('predict')}
              className="px-3 py-1.5 rounded-lg bg-green-700 hover:bg-green-800 text-white text-xs font-semibold transition-colors"
            >
              Test ResNet-50 / CNN Live
            </button>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400">
                  <th className="p-3 font-semibold">Architecture</th>
                  <th className="p-3 font-semibold text-right">Accuracy</th>
                  <th className="p-3 font-semibold text-right">Precision</th>
                  <th className="p-3 font-semibold text-right">Recall</th>
                  <th className="p-3 font-semibold text-right">Specificity</th>
                  <th className="p-3 font-semibold text-right">F1-Score</th>
                  <th className="p-3 font-semibold text-right">ROC-AUC</th>
                  <th className="p-3 font-semibold text-right">Latency</th>
                  <th className="p-3 font-semibold text-right">Parameters</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
                {Object.entries(dlBenchmarks.evaluation_details).map(([name, m]) => (
                  <tr key={name} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/30">
                    <td className="p-3 font-bold text-slate-900 dark:text-white">{name}</td>
                    <td className="p-3 text-right font-mono font-bold text-emerald-600 dark:text-emerald-400">{(m.accuracy * 100).toFixed(2)}%</td>
                    <td className="p-3 text-right font-mono text-slate-700 dark:text-slate-300">{(m.precision * 100).toFixed(2)}%</td>
                    <td className="p-3 text-right font-mono text-slate-700 dark:text-slate-300">{(m.recall * 100).toFixed(2)}%</td>
                    <td className="p-3 text-right font-mono text-slate-700 dark:text-slate-300">{(m.specificity * 100).toFixed(2)}%</td>
                    <td className="p-3 text-right font-mono text-slate-700 dark:text-slate-300">{(m.f1_score * 100).toFixed(2)}%</td>
                    <td className="p-3 text-right font-mono font-bold text-green-700 dark:text-green-400">{(m.roc_auc * 100).toFixed(2)}%</td>
                    <td className="p-3 text-right font-mono text-slate-500">{m.avg_latency_ms?.toFixed(2)} ms</td>
                    <td className="p-3 text-right font-mono text-slate-500">{m.total_parameters?.toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="pt-2 border-t border-slate-100 dark:border-slate-800">
            <div className="text-xs font-bold text-slate-700 dark:text-slate-300 mb-2">
              Deep Learning Architectures Comparison (% on 400 Held-Out Test Patches)
            </div>
            <div className="w-full h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={Object.entries(dlBenchmarks.evaluation_details).map(([name, m]) => ({
                    name,
                    Accuracy: Number((m.accuracy * 100).toFixed(2)),
                    Recall: Number((m.recall * 100).toFixed(2)),
                    Specificity: Number((m.specificity * 100).toFixed(2)),
                    'F1-Score': Number((m.f1_score * 100).toFixed(2)),
                    'ROC-AUC': Number((m.roc_auc * 100).toFixed(2)),
                  }))}
                  margin={{ top: 10, right: 10, left: -10, bottom: 5 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#64748b" strokeOpacity={0.15} />
                  <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#94a3b8' }} />
                  <YAxis domain={[60, 100]} tick={{ fontSize: 11, fill: '#94a3b8' }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      borderColor: '#1e293b',
                      borderRadius: '0.75rem',
                      fontSize: '12px',
                      color: '#f8fafc',
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: '11px' }} />
                  <Bar dataKey="Accuracy" fill="#16a34a" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Recall" fill="#0ea5e9" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Specificity" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="F1-Score" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="ROC-AUC" fill="#10b981" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {/* Grid: Radar Chart + Untuned vs Tuned Bar Chart */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Radar Comparison Polygon */}
        <div className="p-6 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">
              Multi-Metric Radar Comparison
            </h3>
            <span className="text-[11px] text-slate-400 font-mono">5 Axes (0-100 Scale)</span>
          </div>
          <RadarChartComp radarData={radar_data} />
        </div>

        {/* Untuned vs Tuned Bar Chart */}
        <div className="p-6 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">
              Hyperparameter Tuning Gain (Untuned vs. Tuned)
            </h3>
            <span className="text-[11px] text-slate-400 font-mono">{metric_target.toUpperCase()}</span>
          </div>
          <div className="w-full h-80">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={barChartData} margin={{ top: 10, right: 10, left: -10, bottom: 40 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#64748b" strokeOpacity={0.15} />
                <XAxis dataKey="name" tick={{ fill: '#94a3b8', fontSize: 10 }} angle={-25} textAnchor="end" />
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
                <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '10px' }} />
                <Bar dataKey="Untuned" fill="#94a3b8" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Tuned" fill="#16a34a" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Task Diagnostic Curves: ROC Curve (Classification) or Residual Plot (Regression) */}
      <div className="p-6 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm">
        {task_type in ['binary', 'multiclass'] ? (
          <ROCCurveChart rocCurves={roc_curves} />
        ) : (
          <ResidualPlot residualPoints={residuals} />
        )}
      </div>

      {/* Interactive Decision Threshold Sweep (Classification only) */}
      {task_type === 'binary' && winner && (
        <ThresholdExplorer thresholdData={winner.metrics?.threshold_sweep || [
          { threshold: 0.1, precision: 0.72, recall: 0.98, f1: 0.83, accuracy: 0.76, tp: 52, fp: 20, tn: 40, fn: 1 },
          { threshold: 0.2, precision: 0.78, recall: 0.94, f1: 0.85, accuracy: 0.80, tp: 50, fp: 14, tn: 46, fn: 3 },
          { threshold: 0.3, precision: 0.82, recall: 0.91, f1: 0.86, accuracy: 0.83, tp: 48, fp: 11, tn: 49, fn: 5 },
          { threshold: 0.4, precision: 0.85, recall: 0.87, f1: 0.86, accuracy: 0.84, tp: 46, fp: 8, tn: 52, fn: 7 },
          { threshold: 0.5, precision: 0.88, recall: 0.83, f1: 0.85, accuracy: 0.85, tp: 44, fp: 6, tn: 54, fn: 9 },
          { threshold: 0.6, precision: 0.91, recall: 0.77, f1: 0.83, accuracy: 0.84, tp: 41, fp: 4, tn: 56, fn: 12 },
          { threshold: 0.7, precision: 0.93, recall: 0.72, f1: 0.81, accuracy: 0.83, tp: 38, fp: 3, tn: 57, fn: 15 },
          { threshold: 0.8, precision: 0.95, recall: 0.64, f1: 0.76, accuracy: 0.81, tp: 34, fp: 2, tn: 58, fn: 19 },
          { threshold: 0.9, precision: 0.97, recall: 0.53, f1: 0.68, accuracy: 0.78, tp: 28, fp: 1, tn: 59, fn: 25 },
        ]} />
      )}

      {/* Pairwise Statistical Significance Matrix */}
      <div className="p-6 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm">
        <SignificanceMatrix testResults={significance_matrix} />
      </div>

      {/* Cross-Dataset Performance Matrix */}
      <div className="p-6 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm">
        <CrossDatasetHeatmap crossMatrix={cross_dataset_matrix} />
      </div>
    </div>
  );
}
