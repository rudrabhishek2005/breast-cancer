import React from 'react';
import { CheckCircle2, MinusCircle } from 'lucide-react';

export function SignificanceMatrix({ testResults }) {
  if (!testResults || testResults.length === 0) {
    return <div className="p-8 text-center text-sm text-slate-400">No significance test results available.</div>;
  }

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between text-xs text-slate-500">
        <span>Cross-Validation Hypothesis Tests (α = 0.05)</span>
        <span>Paired Student's t-test & Wilcoxon Signed-Rank</span>
      </div>

      <div className="overflow-x-auto border border-slate-200 dark:border-slate-800 rounded-xl bg-white dark:bg-slate-900 shadow-sm">
        <table className="w-full text-left border-collapse text-xs">
          <thead>
            <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-800/50">
              <th className="p-3 font-semibold text-slate-500">Model Pair</th>
              <th className="p-3 font-semibold text-slate-500 text-center">Score Delta (A vs B)</th>
              <th className="p-3 font-semibold text-slate-500 text-center">Paired t-test (p-value)</th>
              <th className="p-3 font-semibold text-slate-500 text-center">Wilcoxon (p-value)</th>
              <th className="p-3 font-semibold text-slate-500 text-center">Significance</th>
              <th className="p-3 font-semibold text-slate-500">Conclusion</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
            {testResults.map((r, idx) => {
              const delta = roundDec(r.mean_a - r.mean_b, 4);
              return (
                <tr key={idx} className="hover:bg-slate-50 dark:hover:bg-slate-800/40 transition-colors">
                  <td className="p-3 font-medium text-slate-900 dark:text-slate-100">
                    <span className="font-semibold text-brand-600 dark:text-brand-400">{r.model_a_display}</span>
                    <span className="text-slate-400 mx-1.5">vs</span>
                    <span className="text-slate-700 dark:text-slate-300">{r.model_b_display}</span>
                  </td>
                  <td className="p-3 text-center font-mono font-medium">
                    <span className={delta >= 0 ? 'text-emerald-600 dark:text-emerald-400' : 'text-rose-600 dark:text-rose-400'}>
                      {delta >= 0 ? `+${delta}` : delta}
                    </span>
                  </td>
                  <td className="p-3 text-center font-mono">
                    <span className="text-slate-700 dark:text-slate-300">
                      p = {r.t_p_value !== null ? r.t_p_value.toFixed(4) : 'N/A'}
                    </span>
                    <span className="text-[10px] text-slate-400 block font-sans">t = {r.t_stat}</span>
                  </td>
                  <td className="p-3 text-center font-mono">
                    <span className="text-slate-700 dark:text-slate-300">
                      p = {r.wilcoxon_p_value !== null ? r.wilcoxon_p_value.toFixed(4) : 'N/A'}
                    </span>
                    <span className="text-[10px] text-slate-400 block font-sans">w = {r.wilcoxon_stat}</span>
                  </td>
                  <td className="p-3 text-center">
                    {r.is_significant ? (
                      <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-emerald-100 text-emerald-800 dark:bg-emerald-950/60 dark:text-emerald-300 border border-emerald-300 dark:border-emerald-800">
                        <CheckCircle2 className="w-3 h-3" />
                        Significant
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-medium bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-400">
                        <MinusCircle className="w-3 h-3" />
                        Inconclusive
                      </span>
                    )}
                  </td>
                  <td className="p-3 text-[11px] text-slate-600 dark:text-slate-400 max-w-xs">
                    {r.summary}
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

function roundDec(val, dec = 4) {
  if (val === null || val === undefined || isNaN(val)) return 0;
  return Number(val).toFixed(dec);
}
