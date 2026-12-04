import React from 'react';
import {
  LineChart,
  Line,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer
} from 'recharts';

export function OptimizationHistoryChart({ historyData }) {
  if (!historyData || historyData.length === 0) {
    return <div className="p-8 text-center text-sm text-slate-400">No Optuna optimization history available.</div>;
  }

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between text-xs text-slate-500">
        <span>Optuna TPE Convergence Curve</span>
        <span className="font-semibold text-emerald-500">Objective Metric (Maximize)</span>
      </div>
      <div className="w-full h-64">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={historyData} margin={{ top: 10, right: 20, left: -10, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#64748b" strokeOpacity={0.15} />
            <XAxis
              dataKey="trial"
              label={{ value: 'Trial Number', position: 'insideBottom', offset: -5, fill: '#94a3b8', fontSize: 10 }}
              tick={{ fill: '#94a3b8', fontSize: 10 }}
            />
            <YAxis
              domain={['auto', 'auto']}
              tick={{ fill: '#94a3b8', fontSize: 10 }}
              label={{ value: 'Score', angle: -90, position: 'insideLeft', fill: '#94a3b8', fontSize: 10 }}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: '#0f172a',
                borderColor: '#334155',
                borderRadius: '0.75rem',
                color: '#f8fafc',
                fontSize: '11px'
              }}
            />
            <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '8px' }} />
            
            {/* Best so far step curve */}
            <Line
              type="stepAfter"
              dataKey="best_so_far"
              name="Best Value Found"
              stroke="#10b981"
              strokeWidth={2.5}
              dot={false}
            />
            {/* Trial scatter dots */}
            <Line
              type="monotone"
              dataKey="value"
              name="Trial Objective Score"
              stroke="#818cf8"
              strokeWidth={1}
              dot={{ r: 3, fill: '#6366f1' }}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
