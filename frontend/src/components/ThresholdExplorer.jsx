import React, { useState } from 'react';
import { Sliders, ShieldCheck } from 'lucide-react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  ReferenceLine
} from 'recharts';

export function ThresholdExplorer({ thresholdData }) {
  const [threshold, setThreshold] = useState(0.50);

  if (!thresholdData || thresholdData.length === 0) {
    return null;
  }

  // Find closest threshold record
  let activeRecord = thresholdData[0];
  let minDiff = 999;
  thresholdData.forEach(item => {
    const diff = Math.abs(item.threshold - threshold);
    if (diff < minDiff) {
      minDiff = diff;
      activeRecord = item;
    }
  });

  return (
    <div className="p-6 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h3 className="text-sm font-bold text-slate-900 dark:text-white flex items-center gap-2">
            <Sliders className="w-4 h-4 text-green-600" />
            <span>Interactive Decision Threshold Tuning</span>
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            Slide threshold to balance Precision vs. Recall requirements for high-cost false positives/negatives.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <span className="text-xs font-semibold text-slate-500">Threshold:</span>
          <span className="text-lg font-black font-mono text-green-700 dark:text-green-400 px-3 py-1 rounded-xl bg-green-50 dark:bg-green-950/60 border border-green-200 dark:border-green-800">
            {threshold.toFixed(2)}
          </span>
        </div>
      </div>

      {/* Slider */}
      <div className="space-y-1">
        <input
          type="range"
          min="0.05"
          max="0.95"
          step="0.05"
          value={threshold}
          onChange={(e) => setThreshold(parseFloat(e.target.value))}
          className="w-full accent-green-600 cursor-pointer h-2 bg-slate-100 dark:bg-slate-800 rounded-lg"
        />
        <div className="flex justify-between text-[10px] text-slate-400 font-mono">
          <span>0.05 (High Recall)</span>
          <span>0.50 (Standard)</span>
          <span>0.95 (High Precision)</span>
        </div>
      </div>

      {/* Metrics at Active Threshold */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono">
        <div className="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/60 border border-slate-200/80 dark:border-slate-700/80 text-center">
          <span className="text-[10px] text-slate-400 uppercase block font-sans">Precision</span>
          <span className="text-lg font-bold text-slate-900 dark:text-white">
            {(activeRecord.precision * 100).toFixed(1)}%
          </span>
        </div>

        <div className="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/60 border border-slate-200/80 dark:border-slate-700/80 text-center">
          <span className="text-[10px] text-slate-400 uppercase block font-sans">Recall</span>
          <span className="text-lg font-bold text-slate-900 dark:text-white">
            {(activeRecord.recall * 100).toFixed(1)}%
          </span>
        </div>

        <div className="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/60 border border-slate-200/80 dark:border-slate-700/80 text-center">
          <span className="text-[10px] text-slate-400 uppercase block font-sans">F1-Score</span>
          <span className="text-lg font-bold text-emerald-600 dark:text-emerald-400">
            {activeRecord.f1.toFixed(4)}
          </span>
        </div>

        <div className="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/60 border border-slate-200/80 dark:border-slate-700/80 text-center">
          <span className="text-[10px] text-slate-400 uppercase block font-sans">Accuracy</span>
          <span className="text-lg font-bold text-slate-900 dark:text-white">
            {(activeRecord.accuracy * 100).toFixed(1)}%
          </span>
        </div>
      </div>

      {/* Precision-Recall Tradeoff Curve */}
      <div className="w-full h-56 pt-2">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={thresholdData} margin={{ top: 5, right: 20, left: -10, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#64748b" strokeOpacity={0.15} />
            <XAxis dataKey="threshold" tick={{ fill: '#94a3b8', fontSize: 10 }} label={{ value: 'Decision Threshold', position: 'insideBottom', offset: -5, fill: '#94a3b8', fontSize: 10 }} />
            <YAxis domain={[0, 1]} tick={{ fill: '#94a3b8', fontSize: 10 }} />
            <Tooltip
              contentStyle={{
                backgroundColor: '#0f172a',
                borderColor: '#334155',
                borderRadius: '0.75rem',
                color: '#f8fafc',
                fontSize: '11px'
              }}
            />
            <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '5px' }} />
            <ReferenceLine x={threshold} stroke="#f59e0b" strokeWidth={2} strokeDasharray="3 3" />
            <Line type="monotone" dataKey="precision" name="Precision" stroke="#16a34a" strokeWidth={2} dot={false} />
            <Line type="monotone" dataKey="recall" name="Recall" stroke="#10b981" strokeWidth={2} dot={false} />
            <Line type="monotone" dataKey="f1" name="F1 Score" stroke="#f43f5e" strokeWidth={2} dot={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>

      {/* Dynamic Contingency Matrix */}
      <div className="flex items-center justify-center gap-6 pt-2 text-xs font-mono">
        <div className="p-3 rounded-xl border border-emerald-200 dark:border-emerald-900 bg-emerald-50/50 dark:bg-emerald-950/20 text-center">
          <span className="text-[10px] text-slate-400 block font-sans">True Positives (TP)</span>
          <span className="text-base font-bold text-emerald-600 dark:text-emerald-400">{activeRecord.tp}</span>
        </div>
        <div className="p-3 rounded-xl border border-rose-200 dark:border-rose-900 bg-rose-50/50 dark:bg-rose-950/20 text-center">
          <span className="text-[10px] text-slate-400 block font-sans">False Positives (FP)</span>
          <span className="text-base font-bold text-rose-600 dark:text-rose-400">{activeRecord.fp}</span>
        </div>
        <div className="p-3 rounded-xl border border-rose-200 dark:border-rose-900 bg-rose-50/50 dark:bg-rose-950/20 text-center">
          <span className="text-[10px] text-slate-400 block font-sans">False Negatives (FN)</span>
          <span className="text-base font-bold text-rose-600 dark:text-rose-400">{activeRecord.fn}</span>
        </div>
        <div className="p-3 rounded-xl border border-emerald-200 dark:border-emerald-900 bg-emerald-50/50 dark:bg-emerald-950/20 text-center">
          <span className="text-[10px] text-slate-400 block font-sans">True Negatives (TN)</span>
          <span className="text-base font-bold text-emerald-600 dark:text-emerald-400">{activeRecord.tn}</span>
        </div>
      </div>
    </div>
  );
}
