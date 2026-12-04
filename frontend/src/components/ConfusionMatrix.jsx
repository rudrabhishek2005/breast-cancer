import React, { useState } from 'react';

export function ConfusionMatrix({ matrixData }) {
  const [showNormalized, setShowNormalized] = useState(false);

  if (!matrixData || !matrixData.labels || !matrixData.raw_matrix) {
    return <div className="p-8 text-center text-sm text-slate-400">No confusion matrix available.</div>;
  }

  const { labels, raw_matrix, normalized_matrix } = matrixData;
  const activeMatrix = showNormalized ? normalized_matrix : raw_matrix;

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between text-xs">
        <span className="font-semibold text-slate-700 dark:text-slate-300">
          Confusion Matrix ({labels.length} Classes)
        </span>
        <button
          onClick={() => setShowNormalized(!showNormalized)}
          className="px-2.5 py-1 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-100 dark:bg-slate-800 text-[11px] font-medium text-slate-700 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700 transition-colors"
        >
          {showNormalized ? 'Show Counts' : 'Show Normalized (%)'}
        </button>
      </div>

      <div className="overflow-x-auto pb-2 flex justify-center">
        <table className="border-collapse">
          <thead>
            <tr>
              <th className="p-2 text-[10px] font-mono text-slate-400">Actual \ Pred</th>
              {labels.map((lbl, idx) => (
                <th key={idx} className="p-2 text-[11px] font-mono font-bold text-slate-600 dark:text-slate-300 min-w-[70px]">
                  {lbl}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {labels.map((rowLabel, rIdx) => (
              <tr key={rIdx}>
                <td className="p-2 text-[11px] font-mono font-bold text-slate-600 dark:text-slate-300 text-right">
                  {rowLabel}
                </td>
                {labels.map((colLabel, cIdx) => {
                  const val = activeMatrix[rIdx][cIdx];
                  const isDiagonal = rIdx === cIdx;
                  const rate = normalized_matrix ? normalized_matrix[rIdx][cIdx] : 0.5;

                  // High diagonal is good (emerald/teal), high off-diagonal is error (rose)
                  let bgStyle = '';
                  if (isDiagonal) {
                    bgStyle = `rgba(16, 185, 129, ${Math.max(0.15, rate)})`;
                  } else {
                    bgStyle = `rgba(244, 63, 94, ${Math.max(0.05, rate * 1.5)})`;
                  }

                  return (
                    <td
                      key={cIdx}
                      style={{ backgroundColor: bgStyle }}
                      className="p-3 text-center text-xs font-mono font-bold border border-white/10 dark:border-slate-800/40 rounded-sm"
                    >
                      {showNormalized ? `${(val * 100).toFixed(1)}%` : val}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="text-[11px] text-center text-slate-400">
        Rows represent Actual True Classes; Columns represent Model Predictions.
      </p>
    </div>
  );
}
