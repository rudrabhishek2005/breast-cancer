import React, { useState, useEffect } from 'react';
import { api } from '../api/client';
import {
  ShieldAlert,
  ShieldCheck,
  AlertTriangle,
  Info,
  CheckCircle2,
  TrendingUp,
  BarChart2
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

export function DataDriftView({ datasetId }) {
  const [driftData, setDriftData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [selectedFeature, setSelectedFeature] = useState(null);

  useEffect(() => {
    if (!datasetId) return;
    setLoading(true);
    api.getDatasetDrift(datasetId)
      .then(res => {
        setDriftData(res);
        if (res.features && res.features.length > 0) {
          setSelectedFeature(res.features[0]);
        }
        setLoading(false);
      })
      .catch(err => {
        console.error(err);
        setLoading(false);
      });
  }, [datasetId]);

  if (loading) {
    return (
      <div className="p-12 text-center space-y-3">
        <div className="w-10 h-10 border-4 border-brand-500 border-t-transparent rounded-full animate-spin mx-auto" />
        <p className="text-xs text-slate-500 font-medium">Computing Kolmogorov-Smirnov test and PSI across splits...</p>
      </div>
    );
  }

  if (!driftData) {
    return <div className="p-8 text-center text-sm text-slate-400">Failed to load drift telemetry.</div>;
  }

  const {
    train_samples,
    test_samples,
    drift_detected_features,
    total_features,
    drift_share_pct,
    overall_status,
    features
  } = driftData;

  const isHealthy = drift_detected_features === 0;

  return (
    <div className="space-y-6">
      {/* Overview Stat Row */}
      <div className="grid grid-cols-1 sm:grid-cols-4 gap-4">
        <div className="p-4 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm">
          <span className="text-[10px] text-slate-400 uppercase font-mono block">Overall Stability</span>
          <div className="flex items-center gap-1.5 mt-1">
            {isHealthy ? (
              <ShieldCheck className="w-4 h-4 text-emerald-500 shrink-0" />
            ) : (
              <AlertTriangle className="w-4 h-4 text-amber-500 shrink-0" />
            )}
            <span className={`text-xs font-bold ${isHealthy ? 'text-emerald-600 dark:text-emerald-400' : 'text-amber-600 dark:text-amber-400'}`}>
              {overall_status}
            </span>
          </div>
        </div>

        <div className="p-4 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm">
          <span className="text-[10px] text-slate-400 uppercase font-mono block">Drifted Features</span>
          <span className="text-xl font-extrabold text-slate-900 dark:text-white">
            {drift_detected_features} / {total_features}
          </span>
          <span className="text-[10px] text-slate-400 block mt-0.5">({drift_share_pct}% of schema)</span>
        </div>

        <div className="p-4 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm">
          <span className="text-[10px] text-slate-400 uppercase font-mono block">Train Split Size</span>
          <span className="text-xl font-extrabold text-slate-900 dark:text-white">{train_samples.toLocaleString()}</span>
          <span className="text-[10px] text-slate-400 block mt-0.5">75% partition</span>
        </div>

        <div className="p-4 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm">
          <span className="text-[10px] text-slate-400 uppercase font-mono block">Test Split Size</span>
          <span className="text-xl font-extrabold text-slate-900 dark:text-white">{test_samples.toLocaleString()}</span>
          <span className="text-[10px] text-slate-400 block mt-0.5">25% partition</span>
        </div>
      </div>

      {/* Grid: Feature Table on Left, Train vs Test Overlay Histogram on Right */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Table of features */}
        <div className="p-5 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm space-y-3">
          <h3 className="text-xs font-bold uppercase tracking-wider text-slate-500">
            Kolmogorov-Smirnov (KS) Hypothesis Tests
          </h3>

          <div className="overflow-x-auto border border-slate-200 dark:border-slate-800 rounded-xl max-h-96">
            <table className="w-full text-left border-collapse text-xs">
              <thead className="sticky top-0 bg-slate-50 dark:bg-slate-800 z-10">
                <tr className="border-b border-slate-200 dark:border-slate-800 text-[11px] text-slate-500">
                  <th className="p-2.5 font-semibold">Feature</th>
                  <th className="p-2.5 font-semibold text-center">KS Stat</th>
                  <th className="p-2.5 font-semibold text-center">p-value</th>
                  <th className="p-2.5 font-semibold text-center">PSI</th>
                  <th className="p-2.5 font-semibold text-center">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800 font-mono">
                {features.map(f => {
                  const isSelected = selectedFeature?.feature === f.feature;
                  return (
                    <tr
                      key={f.feature}
                      onClick={() => setSelectedFeature(f)}
                      className={`cursor-pointer transition-colors ${
                        isSelected
                          ? 'bg-brand-50/70 dark:bg-brand-950/40 font-bold'
                          : 'hover:bg-slate-50 dark:hover:bg-slate-800/40'
                      }`}
                    >
                      <td className="p-2.5 font-sans font-semibold text-slate-900 dark:text-white flex items-center gap-1.5">
                        <span className={`w-2 h-2 rounded-full ${f.is_drift ? 'bg-rose-500' : 'bg-emerald-500'}`} />
                        <span>{f.feature}</span>
                      </td>
                      <td className="p-2.5 text-center text-slate-700 dark:text-slate-300">{f.statistic}</td>
                      <td className="p-2.5 text-center font-bold">
                        <span className={f.is_drift ? 'text-rose-500' : 'text-slate-700 dark:text-slate-300'}>
                          {f.p_value}
                        </span>
                      </td>
                      <td className="p-2.5 text-center text-slate-500">{f.psi || '-'}</td>
                      <td className="p-2.5 text-center">
                        <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                          f.is_drift
                            ? 'bg-rose-100 text-rose-700 dark:bg-rose-950 dark:text-rose-300'
                            : 'bg-emerald-100 text-emerald-700 dark:bg-emerald-950 dark:text-emerald-300'
                        }`}>
                          {f.drift_status}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* Train vs Test Distribution Chart */}
        <div className="p-5 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-500">
              Distribution Comparison: <span className="text-brand-600 dark:text-brand-400 font-bold">{selectedFeature?.feature}</span>
            </h3>
            <span className="text-[10px] font-mono text-slate-400">Train vs. Test Overlay (%)</span>
          </div>

          {selectedFeature && selectedFeature.histogram && selectedFeature.histogram.length > 0 ? (
            <div className="w-full h-80">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={selectedFeature.histogram} margin={{ top: 10, right: 10, left: -10, bottom: 30 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#64748b" strokeOpacity={0.15} />
                  <XAxis dataKey="bin" tick={{ fill: '#94a3b8', fontSize: 10 }} angle={-25} textAnchor="end" />
                  <YAxis tick={{ fill: '#94a3b8', fontSize: 10 }} unit="%" />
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
                  <Bar dataKey="train_pct" name="Train Set Distribution" fill="#6366f1" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="test_pct" name="Test Set Distribution" fill="#10b981" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="p-12 text-center text-xs text-slate-400">
              Select a feature from the table to view its Train vs Test distribution breakdown.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
