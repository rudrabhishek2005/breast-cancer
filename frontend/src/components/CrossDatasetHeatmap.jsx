import React from 'react';

export function CrossDatasetHeatmap({ crossMatrix }) {
  if (!crossMatrix || Object.keys(crossMatrix).length === 0) {
    return <div className="p-8 text-center text-sm text-slate-400">No cross-dataset benchmark matrix available.</div>;
  }

  const models = Object.keys(crossMatrix);
  // Extract all dataset names across all models
  const datasetNamesSet = new Set();
  models.forEach(m => {
    Object.keys(crossMatrix[m] || {}).forEach(d => datasetNamesSet.add(d));
  });
  const datasets = Array.from(datasetNamesSet);

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between text-xs text-slate-500">
        <span>Cross-Dataset Benchmark Matrix (Model × Dataset)</span>
        <span>Primary Metric Normalization</span>
      </div>

      <div className="overflow-x-auto border border-slate-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 shadow-sm p-2">
        <table className="w-full text-left border-collapse text-xs">
          <thead>
            <tr className="border-b border-slate-200 dark:border-slate-800">
              <th className="p-3 font-semibold text-slate-500">Model Architecture</th>
              {datasets.map(d => (
                <th key={d} className="p-3 font-semibold text-slate-700 dark:text-slate-300 text-center">
                  {d}
                </th>
              ))}
              <th className="p-3 font-semibold text-slate-500 text-center">Avg Cross-Score</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
            {models.map(m => {
              const scores = datasets.map(d => crossMatrix[m]?.[d]);
              const validScores = scores.filter(s => s !== undefined && s !== null);
              const avgScore = validScores.length > 0
                ? (validScores.reduce((a, b) => a + b, 0) / validScores.length).toFixed(3)
                : '-';

              return (
                <tr key={m} className="hover:bg-slate-50 dark:hover:bg-slate-800/40 transition-colors">
                  <td className="p-3 font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-2">
                    <span className="w-2 h-2 rounded-full bg-brand-500" />
                    <span>{m}</span>
                  </td>
                  {datasets.map(d => {
                    const score = crossMatrix[m]?.[d];
                    const bgOpacity = score ? Math.min(0.85, Math.max(0.15, score)) : 0;
                    return (
                      <td
                        key={d}
                        className="p-3 text-center font-mono font-bold"
                        style={{
                          backgroundColor: score ? `rgba(99, 102, 241, ${bgOpacity * 0.3})` : 'transparent'
                        }}
                      >
                        {score !== undefined ? score.toFixed(3) : '-'}
                      </td>
                    );
                  })}
                  <td className="p-3 text-center font-mono font-extrabold text-brand-600 dark:text-brand-400 bg-brand-50/50 dark:bg-brand-950/20">
                    {avgScore}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
