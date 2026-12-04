import React from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer
} from 'recharts';

export function ParameterImportanceChart({ importances }) {
  if (!importances || Object.keys(importances).length === 0) {
    return <div className="p-8 text-center text-sm text-slate-400">No parameter importance data available.</div>;
  }

  const data = Object.entries(importances).map(([param, value]) => ({
    param,
    importance: Math.round(value * 1000) / 10, // percentage
  })).sort((a, b) => b.importance - a.importance);

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between text-xs text-slate-500">
        <span>Optuna Hyperparameter Importance (fANOVA)</span>
        <span>Impact Share (%)</span>
      </div>
      <div className="w-full h-64">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart
            layout="vertical"
            data={data}
            margin={{ top: 5, right: 30, left: 40, bottom: 5 }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="#64748b" strokeOpacity={0.15} horizontal={false} />
            <XAxis type="number" tick={{ fill: '#94a3b8', fontSize: 10 }} unit="%" />
            <YAxis
              dataKey="param"
              type="category"
              tick={{ fill: '#94a3b8', fontSize: 10 }}
              width={90}
            />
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
            <Bar dataKey="importance" fill="#6366f1" radius={[0, 4, 4, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
