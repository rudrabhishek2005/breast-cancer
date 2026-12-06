import React from 'react';

export function MetricCard({ title, value, subtitle, gain, icon: Icon, color = 'brand' }) {
  const colorMap = {
    brand: 'text-green-600 bg-green-50 dark:bg-green-950/40 border-green-200 dark:border-green-900',
    red: 'text-green-600 bg-green-50 dark:bg-green-950/40 border-green-200 dark:border-green-900',
    emerald: 'text-emerald-500 bg-emerald-50 dark:bg-emerald-950/40 border-emerald-200 dark:border-emerald-900',
    teal: 'text-green-700 bg-green-50 dark:bg-green-950/40 border-green-200 dark:border-green-900',
    cyan: 'text-green-700 bg-green-50 dark:bg-green-950/40 border-green-200 dark:border-green-900',
    sky: 'text-green-700 bg-green-50 dark:bg-green-950/40 border-green-200 dark:border-green-900',
    amber: 'text-amber-500 bg-amber-50 dark:bg-amber-950/40 border-amber-200 dark:border-amber-900',
  };

  return (
    <div className="p-5 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm hover:shadow-md transition-shadow relative overflow-hidden group">
      <div className="flex items-start justify-between">
        <div className="space-y-1">
          <p className="text-xs font-semibold text-slate-500 dark:text-slate-400 uppercase tracking-wider">{title}</p>
          <div className="flex items-baseline gap-2">
            <h3 className="text-2xl font-extrabold tracking-tight text-slate-900 dark:text-white">{value}</h3>
            {gain !== undefined && gain !== null && (
              <span className={`text-xs font-bold px-1.5 py-0.5 rounded ${
                gain >= 0
                  ? 'bg-emerald-100 dark:bg-emerald-950 text-emerald-700 dark:text-emerald-400 border border-emerald-300 dark:border-emerald-800'
                  : 'bg-rose-100 dark:bg-rose-950 text-rose-700 dark:text-rose-400'
              }`}>
                {gain >= 0 ? `+${gain}%` : `${gain}%`}
              </span>
            )}
          </div>
          {subtitle && (
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5 font-medium">{subtitle}</p>
          )}
        </div>
        {Icon && (
          <div className={`p-3 rounded-xl border ${colorMap[color] || colorMap.brand} group-hover:scale-110 transition-transform`}>
            <Icon className="w-5 h-5" />
          </div>
        )}
      </div>
    </div>
  );
}
