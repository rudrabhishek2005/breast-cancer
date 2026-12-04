import React from 'react';
import {
  Radar,
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  ResponsiveContainer,
  Tooltip,
  Legend
} from 'recharts';

const MODEL_COLORS = [
  '#0284c7', // Medical Sky / Navy
  '#0d9488', // Clinical Teal
  '#059669', // Diagnostic Emerald
  '#0369a1', // Deep Hospital Blue
  '#0891b2', // Clinical Cyan
  '#d97706', // Clinical Amber
  '#e11d48', // Clinical Rose
];

export function RadarChartComp({ radarData }) {
  if (!radarData || radarData.length === 0) {
    return <div className="p-8 text-center text-sm text-slate-400">No radar comparison data available.</div>;
  }

  // Reshape data so each axis is a row for Recharts Radar
  const axes = [
    { key: 'Accuracy_Score', label: 'Primary Performance' },
    { key: 'Speed', label: 'Inference Speed' },
    { key: 'Stability', label: 'CV Stability' },
    { key: 'Tuning_Gain', label: 'Optuna Gain' },
    { key: 'Efficiency', label: 'Serving Efficiency' },
  ];

  const transformedData = axes.map(axis => {
    const row = { subject: axis.label };
    radarData.forEach(modelItem => {
      row[modelItem.model] = modelItem[axis.key] || 50;
    });
    return row;
  });

  const modelNames = radarData.map(d => d.model).slice(0, 5); // display top 5 for clarity

  return (
    <div className="w-full h-80">
      <ResponsiveContainer width="100%" height="100%">
        <RadarChart cx="50%" cy="50%" outerRadius="75%" data={transformedData}>
          <PolarGrid stroke="#64748b" strokeOpacity={0.2} />
          <PolarAngleAxis
            dataKey="subject"
            tick={{ fill: '#94a3b8', fontSize: 11, fontWeight: 600 }}
          />
          <PolarRadiusAxis angle={30} domain={[0, 100]} stroke="#64748b" strokeOpacity={0.2} tick={false} />
          
          {modelNames.map((name, idx) => (
            <Radar
              key={name}
              name={name}
              dataKey={name}
              stroke={MODEL_COLORS[idx % MODEL_COLORS.length]}
              fill={MODEL_COLORS[idx % MODEL_COLORS.length]}
              fillOpacity={idx === 0 ? 0.35 : 0.15}
              strokeWidth={idx === 0 ? 2.5 : 1.5}
            />
          ))}

          <Tooltip
            contentStyle={{
              backgroundColor: '#0f172a',
              borderColor: '#334155',
              borderRadius: '0.75rem',
              color: '#f8fafc',
              fontSize: '11px',
              fontWeight: 500
            }}
          />
          <Legend
            wrapperStyle={{ fontSize: '11px', paddingTop: '10px' }}
          />
        </RadarChart>
      </ResponsiveContainer>
    </div>
  );
}
