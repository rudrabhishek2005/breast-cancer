import React, { useState } from 'react';

export function CorrelationHeatmap({ matrix }) {
  const [hoveredCell, setHoveredCell] = useState(null);

  if (!matrix || Object.keys(matrix).length === 0) {
    return (
      <div className="p-8 text-center text-sm text-slate-400">
        No numerical correlation data available.
      </div>
    );
  }

  const columns = Object.keys(matrix);

  // Helper function to interpolate colors (-1 to +1)
  const getCellColor = (val) => {
    if (val === undefined || val === null || isNaN(val)) return 'rgba(148, 163, 184, 0.2)';
    // Map -1 to 0 (Clinical Rose) and 0 to 1 (Medical Navy Sky)
    if (val >= 0) {
      const alpha = Math.min(1, Math.max(0.1, val));
      return `rgba(2, 132, 199, ${alpha})`;
    } else {
      const alpha = Math.min(1, Math.max(0.1, Math.abs(val)));
      return `rgba(244, 63, 94, ${alpha})`;
    }
  };

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
        <span className="font-medium">Pearson Correlation Matrix (r)</span>
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-1">
            <span className="w-3 h-3 rounded bg-rose-500 inline-block" />
            <span>-1.0 (Inverse)</span>
          </div>
          <div className="flex items-center gap-1">
            <span className="w-3 h-3 rounded bg-slate-300 dark:bg-slate-700 inline-block" />
            <span>0.0</span>
          </div>
          <div className="flex items-center gap-1">
            <span className="w-3 h-3 rounded bg-brand-500 inline-block" />
            <span>+1.0 (Positive)</span>
          </div>
        </div>
      </div>

      <div className="overflow-x-auto pb-2 border border-slate-200 dark:border-slate-800 rounded-xl p-3 bg-white dark:bg-slate-900 shadow-sm">
        <table className="border-collapse mx-auto">
          <thead>
            <tr>
              <th className="p-2 text-[11px] font-mono text-slate-400 font-semibold text-right max-w-[100px] truncate" />
              {columns.map(col => (
                <th
                  key={col}
                  className="p-2 text-[10px] font-mono text-slate-500 dark:text-slate-400 font-bold max-w-[70px] truncate -rotate-45 origin-bottom-left h-20 align-bottom"
                  title={col}
                >
                  {col}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {columns.map(rowCol => (
              <tr key={rowCol}>
                <td className="p-2 text-[11px] font-mono text-slate-600 dark:text-slate-300 font-semibold text-right max-w-[110px] truncate" title={rowCol}>
                  {rowCol}
                </td>
                {columns.map(colCol => {
                  const val = matrix[rowCol] ? matrix[rowCol][colCol] : 0.0;
                  const isHovered = hoveredCell && hoveredCell.row === rowCol && hoveredCell.col === colCol;

                  return (
                    <td
                      key={colCol}
                      onMouseEnter={() => setHoveredCell({ row: rowCol, col: colCol, val })}
                      onMouseLeave={() => setHoveredCell(null)}
                      style={{ backgroundColor: getCellColor(val) }}
                      className={`w-11 h-11 text-center text-[10px] font-mono font-bold transition-transform cursor-pointer border border-white/10 ${
                        Math.abs(val) > 0.4 ? 'text-white' : 'text-slate-900 dark:text-slate-100'
                      } ${isHovered ? 'scale-110 shadow-lg z-10' : ''}`}
                      title={`${rowCol} × ${colCol}: ${val}`}
                    >
                      {val !== undefined ? val.toFixed(2) : '-'}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {hoveredCell && (
        <div className="text-center text-xs font-mono font-semibold text-brand-600 dark:text-brand-400">
          {hoveredCell.row} ↔ {hoveredCell.col}: r = {hoveredCell.val}
        </div>
      )}
    </div>
  );
}
