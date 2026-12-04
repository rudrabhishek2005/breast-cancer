import React from 'react';
import {
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine
} from 'recharts';

export function ResidualPlot({ residualPoints }) {
  if (!residualPoints || (!residualPoints.residuals && Object.keys(residualPoints).length === 0)) {
    return <div className="p-8 text-center text-sm text-slate-400">No residual data available for this task.</div>;
  }

  // Handle either single model residuals array or multi-model object
  let points = [];
  if (Array.isArray(residualPoints.residuals)) {
    points = residualPoints.residuals;
  } else if (typeof residualPoints === 'object') {
    const firstKey = Object.keys(residualPoints)[0];
    points = residualPoints[firstKey] || [];
  }

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between text-xs text-slate-500">
        <span>Predicted Values vs. Residuals (y_true - y_pred)</span>
        <span>Ideal: Random dispersion around Zero</span>
      </div>
      <div className="w-full h-72">
        <ResponsiveContainer width="100%" height="100%">
          <ScatterChart margin={{ top: 10, right: 20, left: -10, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#64748b" strokeOpacity={0.15} />
            <XAxis
              dataKey="predicted"
              name="Predicted"
              type="number"
              tick={{ fill: '#94a3b8', fontSize: 10 }}
              label={{ value: 'Predicted Value', position: 'insideBottom', offset: -5, fill: '#94a3b8', fontSize: 10 }}
            />
            <YAxis
              dataKey="residual"
              name="Residual"
              type="number"
              tick={{ fill: '#94a3b8', fontSize: 10 }}
              label={{ value: 'Residual Error', angle: -90, position: 'insideLeft', fill: '#94a3b8', fontSize: 10 }}
            />
            <Tooltip
              cursor={{ strokeDasharray: '3 3' }}
              contentStyle={{
                backgroundColor: '#0f172a',
                borderColor: '#334155',
                borderRadius: '0.75rem',
                color: '#f8fafc',
                fontSize: '11px'
              }}
            />
            <ReferenceLine y={0} stroke="#f43f5e" strokeWidth={1.5} strokeDasharray="4 4" />
            <Scatter name="Residuals" data={points} fill="#6366f1" fillOpacity={0.8} />
          </ScatterChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
