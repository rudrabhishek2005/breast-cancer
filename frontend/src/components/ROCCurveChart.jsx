import React from 'react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer
} from 'recharts';

const COLORS = ['#6366f1', '#10b981', '#f59e0b', '#ec4899', '#06b6d4', '#8b5cf6'];

export function ROCCurveChart({ rocCurves }) {
  if (!rocCurves || Object.keys(rocCurves).length === 0) {
    return <div className="p-8 text-center text-sm text-slate-400">No ROC curve data available for this task.</div>;
  }

  // Combine points into a shared x-axis series (FPR 0.0 -> 1.0)
  const models = Object.keys(rocCurves);
  const samplePointsCount = 25;
  const mergedData = [];

  for (let i = 0; i < samplePointsCount; i++) {
    const fprVal = parseFloat((i / (samplePointsCount - 1)).toFixed(3));
    const point = { fpr: fprVal, random: fprVal };

    models.forEach(modelName => {
      const curve = rocCurves[modelName];
      if (curve && curve.points && curve.points.length > 0) {
        // Find closest FPR
        let closest = curve.points[0];
        let minDiff = 999;
        curve.points.forEach(p => {
          const diff = Math.abs(p.fpr - fprVal);
          if (diff < minDiff) {
            minDiff = diff;
            closest = p;
          }
        });
        point[modelName] = closest.tpr;
      }
    });
    mergedData.push(point);
  }

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between text-xs text-slate-500">
        <span>Receiver Operating Characteristic (ROC)</span>
        <span>Baseline: Chance (AUC = 0.50)</span>
      </div>
      <div className="w-full h-72">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={mergedData} margin={{ top: 10, right: 20, left: -10, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#64748b" strokeOpacity={0.15} />
            <XAxis
              dataKey="fpr"
              label={{ value: 'False Positive Rate (FPR)', position: 'insideBottom', offset: -5, fill: '#94a3b8', fontSize: 10 }}
              tick={{ fill: '#94a3b8', fontSize: 10 }}
              domain={[0, 1]}
            />
            <YAxis
              label={{ value: 'True Positive Rate (TPR)', angle: -90, position: 'insideLeft', fill: '#94a3b8', fontSize: 10 }}
              tick={{ fill: '#94a3b8', fontSize: 10 }}
              domain={[0, 1]}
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
            <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '10px' }} />

            {/* Diagonal baseline */}
            <Line
              type="monotone"
              dataKey="random"
              name="Random Chance"
              stroke="#94a3b8"
              strokeDasharray="4 4"
              dot={false}
              strokeWidth={1.5}
            />

            {models.map((modelName, idx) => (
              <Line
                key={modelName}
                type="monotone"
                dataKey={modelName}
                name={`${modelName} (AUC: ${rocCurves[modelName].auc || 'N/A'})`}
                stroke={COLORS[idx % COLORS.length]}
                strokeWidth={idx === 0 ? 2.5 : 1.8}
                dot={false}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
