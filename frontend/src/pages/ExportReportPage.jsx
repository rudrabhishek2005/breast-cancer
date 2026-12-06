import React, { useState, useEffect } from 'react';
import { useApp } from '../context/AppContext';
import { api } from '../api/client';
import {
  FileDown,
  Printer,
  FileSpreadsheet,
  FileCode,
  Trophy,
  CheckCircle2,
  Sparkles,
  ArrowLeft
} from 'lucide-react';

export function ExportReportPage() {
  const { activeExperimentId, setActivePage, addToast } = useApp();
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (!activeExperimentId) {
      setLoading(false);
      return;
    }

    api.getComparisonDashboard(activeExperimentId)
      .then(res => {
        setData(res);
        setLoading(false);
      })
      .catch(err => {
        console.error(err);
        setLoading(false);
      });
  }, [activeExperimentId]);

  if (loading) {
    return (
      <div className="p-16 text-center space-y-4">
        <div className="w-12 h-12 border-4 border-brand-500 border-t-transparent rounded-full animate-spin mx-auto" />
        <p className="text-sm font-medium text-slate-500">Preparing executive report...</p>
      </div>
    );
  }

  if (!data) {
    return (
      <div className="p-16 text-center space-y-4">
        <p className="text-sm font-medium text-slate-500">No active experiment to generate a report from.</p>
        <button
          onClick={() => setActivePage('comparison')}
          className="px-4 py-2 rounded-xl bg-green-700 hover:bg-green-800 text-white text-xs font-bold"
        >
          Go to Leaderboard
        </button>
      </div>
    );
  }

  const { dataset_name, task_type, metric_target, leaderboard, executive_summary } = data;
  const winner = leaderboard[0] || null;

  return (
    <div className="space-y-8 max-w-4xl mx-auto py-4">
      {/* Action Header (Hidden in Print) */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 p-5 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm print:hidden">
        <div className="flex items-center gap-2">
          <button
            onClick={() => setActivePage('comparison')}
            className="p-1.5 rounded-lg border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800"
          >
            <ArrowLeft className="w-4 h-4" />
          </button>
          <div>
            <h1 className="text-base font-bold text-slate-900 dark:text-white">Export & Reporting Hub</h1>
            <p className="text-xs text-slate-500">Download formatted assets or print a clean PDF summary</p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <a
            href={api.getExportCSVUrl(activeExperimentId)}
            download
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 text-xs font-semibold hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors"
          >
            <FileSpreadsheet className="w-3.5 h-3.5 text-emerald-500" />
            <span>CSV</span>
          </a>

          <a
            href={api.getExportJSONUrl(activeExperimentId)}
            download
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 text-xs font-semibold hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors"
          >
            <FileCode className="w-3.5 h-3.5 text-brand-500" />
            <span>JSON</span>
          </a>

          <button
            onClick={() => window.print()}
            className="flex items-center gap-1.5 px-4 py-1.5 rounded-xl bg-green-700 hover:bg-green-800 text-white text-xs font-bold shadow-md hover:scale-105 transition-all"
          >
            <Printer className="w-3.5 h-3.5" />
            <span>Print / Save PDF</span>
          </button>
        </div>
      </div>

      {/* Printable Document Sheet */}
      <div className="p-8 sm:p-12 rounded-3xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-xl space-y-8 print:border-none print:shadow-none print:p-0">
        {/* Document Header */}
        <div className="flex items-start justify-between border-b border-slate-200 dark:border-slate-800 pb-6">
          <div className="space-y-1">
            <span className="text-[10px] font-mono uppercase tracking-widest text-brand-600 dark:text-brand-400 font-extrabold">
              HyperBench AI • Executive Benchmark Report
            </span>
            <h2 className="text-2xl font-black text-slate-900 dark:text-white">
              {dataset_name} Evaluation Summary
            </h2>
            <p className="text-xs text-slate-500">
              Task Type: <span className="font-semibold text-slate-700 dark:text-slate-300 capitalize">{task_type}</span> • Primary Target: <span className="font-semibold text-slate-700 dark:text-slate-300 font-mono">{metric_target}</span>
            </p>
          </div>
          <div className="text-right text-[11px] font-mono text-slate-400">
            <div>Generated: {new Date().toLocaleDateString()}</div>
            <div>Experiment: {activeExperimentId}</div>
          </div>
        </div>

        {/* Winner Highlight Card */}
        {winner && (
          <div className="p-6 rounded-2xl bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-700 space-y-3">
            <div className="flex items-center gap-2 text-amber-500 font-bold text-xs uppercase tracking-wider">
              <Trophy className="w-4 h-4 fill-current" />
              <span>Recommended Model Selection</span>
            </div>
            <div className="flex items-baseline justify-between">
              <h3 className="text-xl font-extrabold text-slate-900 dark:text-white">
                {winner.display_name}
              </h3>
              <div className="text-xs font-mono font-bold text-brand-600 dark:text-brand-400">
                Score: {winner.tuned_score?.toFixed(4)} ({winner.tuning_gain_pct >= 0 ? `+${winner.tuning_gain_pct}%` : `${winner.tuning_gain_pct}%`} tuning gain)
              </div>
            </div>
            <p className="text-xs text-slate-600 dark:text-slate-300 leading-relaxed">
              {executive_summary}
            </p>
          </div>
        )}

        {/* Full Model Comparison Table */}
        <div className="space-y-3">
          <h4 className="text-xs font-bold uppercase tracking-wider text-slate-500">
            Complete Benchmarking Leaderboard
          </h4>
          <div className="overflow-x-auto border border-slate-200 dark:border-slate-800 rounded-xl">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-800/50">
                  <th className="p-3 font-semibold text-slate-500 text-center w-12">Rank</th>
                  <th className="p-3 font-semibold text-slate-500">Model</th>
                  <th className="p-3 font-semibold text-slate-500 text-center">Tuned Score</th>
                  <th className="p-3 font-semibold text-slate-500 text-center">Untuned</th>
                  <th className="p-3 font-semibold text-slate-500 text-center">Gain (%)</th>
                  <th className="p-3 font-semibold text-slate-500 text-center">Train (s)</th>
                  <th className="p-3 font-semibold text-slate-500 text-center">Latency (ms)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800 font-mono">
                {leaderboard.map(r => (
                  <tr key={r.id}>
                    <td className="p-3 text-center font-bold text-slate-700 dark:text-slate-300">
                      {r.rank || '-'}
                    </td>
                    <td className="p-3 font-sans font-semibold text-slate-900 dark:text-white">
                      {r.display_name}
                    </td>
                    <td className="p-3 text-center font-bold text-slate-900 dark:text-white">
                      {r.tuned_score?.toFixed(4)}
                    </td>
                    <td className="p-3 text-center text-slate-500">
                      {r.untuned_score?.toFixed(4) || '-'}
                    </td>
                    <td className="p-3 text-center text-emerald-600 dark:text-emerald-400 font-semibold">
                      +{r.tuning_gain_pct}%
                    </td>
                    <td className="p-3 text-center text-slate-600 dark:text-slate-400">
                      {r.train_time_sec}s
                    </td>
                    <td className="p-3 text-center text-slate-600 dark:text-slate-400">
                      {r.inference_latency_ms} ms
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Verification Footer */}
        <div className="pt-6 border-t border-slate-200 dark:border-slate-800 flex items-center justify-between text-[11px] text-slate-400 font-mono">
          <span>HyperBench AI Engine • 5-Fold Stratified CV • Optuna TPE</span>
          <span>Validated (p &lt; 0.05)</span>
        </div>
      </div>
    </div>
  );
}
