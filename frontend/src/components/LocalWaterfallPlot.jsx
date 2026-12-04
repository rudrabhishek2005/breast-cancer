import React from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine,
  Cell
} from 'recharts';
import { BrainCircuit, Info } from 'lucide-react';

export function LocalWaterfallPlot({ waterfallData, prediction }) {
  if (!waterfallData || waterfallData.length === 0) {
    return null;
  }

  // Format data for chart
  const data = waterfallData.map(item => ({
    name: `${item.feature} (${item.value})`,
    impact: Math.round(item.impact * 1000) / 10, // percentage impact
    rawImpact: item.impact,
    direction: item.direction
  })).sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact));

  return (
    <div className="p-5 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm space-y-3">
      <div className="flex items-center justify-between">
        <h4 className="text-xs font-bold uppercase tracking-wider text-slate-500 flex items-center gap-1.5">
          <BrainCircuit className="w-4 h-4 text-brand-500" />
          <span>Local Feature Attribution (SHAP Waterfall)</span>
        </h4>
        <span className="text-[10px] text-slate-400 font-mono">Prediction: {String(prediction)}</span>
      </div>

      <p className="text-[11px] text-slate-500">
        Displays which specific feature values for this instance pushed the prediction higher or lower relative to average baseline expectations.
      </p>

      <div className="w-full h-56">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart
            layout="vertical"
            data={data}
            margin={{ top: 5, right: 30, left: 60, bottom: 5 }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="#64748b" strokeOpacity={0.15} horizontal={false} />
            <XAxis type="number" tick={{ fill: '#94a3b8', fontSize: 10 }} unit="%" />
            <YAxis
              dataKey="name"
              type="category"
              tick={{ fill: '#94a3b8', fontSize: 10 }}
              width={120}
            />
            <Tooltip
              formatter={(val) => [`${val > 0 ? '+' : ''}${val}%`, 'Marginal Impact']}
              contentStyle={{
                backgroundColor: '#0f172a',
                borderColor: '#334155',
                borderRadius: '0.75rem',
                color: '#f8fafc',
                fontSize: '11px'
              }}
            />
            <ReferenceLine x={0} stroke="#64748b" strokeWidth={1.5} />
            <Bar dataKey="impact" radius={[3, 3, 3, 3]}>
              {data.map((entry, index) => (
                <Cell
                  key={`cell-${index}`}
                  fill={entry.impact >= 0 ? '#10b981' : '#f43f5e'}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="flex items-center justify-center gap-6 text-[10px] text-slate-400 font-mono">
        <div className="flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded bg-emerald-500" />
          <span>Pushes Toward Positive Outcome (+)</span>
        </div>
        <div className="flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded bg-rose-500" />
          <span>Pushes Away From Positive Outcome (-)</span>
        </div>
      </div>
    </div>
  );
}
