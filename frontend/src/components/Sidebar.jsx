import React from 'react';
import { useApp } from '../context/AppContext';
import {
  LayoutDashboard,
  BarChart3,
  Sliders,
  Scale,
  BrainCircuit,
  Binary,
  BookOpen,
  FileDown
} from 'lucide-react';

export function Sidebar() {
  const { activePage, setActivePage } = useApp();

  const navItems = [
    { id: 'landing', label: 'Overview', icon: LayoutDashboard },
    { id: 'eda', label: 'Dataset Explorer', icon: BarChart3, badge: 'EDA' },
    { id: 'training', label: 'Train & Tune', icon: Sliders, badge: 'Optuna' },
    { id: 'comparison', label: 'Leaderboard', icon: Scale, badge: 'Compare' },
    { id: 'model_detail', label: 'Model Deep Dive', icon: BrainCircuit, badge: 'SHAP' },
    { id: 'predict', label: 'Predict Studio', icon: Binary, badge: 'Live' },
    { id: 'methodology', label: 'Methodology', icon: BookOpen },
    { id: 'report', label: 'Export & Report', icon: FileDown },
  ];

  return (
    <aside className="w-64 shrink-0 border-r border-slate-200 dark:border-slate-800/90 bg-white/90 dark:bg-[#0d131f]/90 backdrop-blur-sm hidden md:flex flex-col justify-between p-4 min-h-[calc(100vh-4rem)]">
      <div className="space-y-6">
        <div>
          <div className="px-3 mb-2 text-[10px] font-bold text-slate-400 dark:text-slate-500 uppercase tracking-widest">
            Platform Navigation
          </div>
          <nav className="space-y-1">
            {navItems.map(item => {
              const Icon = item.icon;
              const isActive = activePage === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setActivePage(item.id)}
                  className={`w-full flex items-center justify-between px-3.5 py-2.5 rounded-xl text-xs font-semibold transition-all ${
                    isActive
                      ? 'bg-green-700 text-white shadow-sm'
                      : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100 hover:bg-slate-100 dark:hover:bg-slate-800/60'
                  }`}
                >
                  <div className="flex items-center gap-3">
                    <Icon className={`w-4 h-4 ${isActive ? 'text-white' : 'text-slate-400 dark:text-slate-500'}`} />
                    <span>{item.label}</span>
                  </div>
                  {item.badge && (
                    <span
                      className={`text-[9px] font-mono px-1.5 py-0.5 rounded uppercase font-bold ${
                        isActive
                          ? 'bg-white/20 text-white'
                          : 'bg-slate-200 dark:bg-slate-800 text-slate-500 dark:text-slate-400'
                      }`}
                    >
                      {item.badge}
                    </span>
                  )}
                </button>
              );
            })}
          </nav>
        </div>
      </div>

      {/* Footer system spec badge */}
      <div className="p-3 rounded-xl bg-slate-100/70 dark:bg-[#182235]/70 border border-slate-200/80 dark:border-[#233048] text-[11px] text-slate-500 dark:text-slate-400 space-y-1">
        <div className="flex items-center justify-between font-mono text-[10px]">
          <span>Optuna TPE</span>
          <span className="text-emerald-500 font-semibold">Active</span>
        </div>
        <div className="flex items-center justify-between font-mono text-[10px]">
          <span>PyTorch + XGB</span>
          <span className="text-brand-500 font-semibold">Ready</span>
        </div>
        <div className="flex items-center justify-between font-mono text-[10px]">
          <span>5-Fold Stratified</span>
          <span className="text-slate-400">Leak-free</span>
        </div>
      </div>
    </aside>
  );
}
