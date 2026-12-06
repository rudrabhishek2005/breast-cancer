import React, { useState } from 'react';
import { useApp } from '../context/AppContext';
import {
  Activity,
  Database,
  Sun,
  Moon,
  Play,
  CheckCircle,
  ChevronDown,
  Search,
  Dna,
  Menu,
  X,
  LayoutDashboard,
  BarChart3,
  Sliders,
  Scale,
  Binary,
  BookOpen,
  FileDown
} from 'lucide-react';

export function Navbar({ onOpenCommandPalette }) {
  const {
    theme,
    toggleTheme,
    datasets,
    selectedDatasetId,
    setSelectedDatasetId,
    activePage,
    setActivePage
  } = useApp();

  const [dropdownOpen, setDropdownOpen] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const currentDataset = datasets.find(d => d.id === selectedDatasetId);

  const navLinks = [
    { id: 'landing', label: 'Overview', icon: LayoutDashboard },
    { id: 'eda', label: 'EDA', icon: BarChart3 },
    { id: 'training', label: 'Train & Tune', icon: Sliders },
    { id: 'comparison', label: 'Leaderboard', icon: Scale },
    { id: 'predict', label: 'Predict', icon: Binary },
    { id: 'methodology', label: 'Methodology', icon: BookOpen },
    { id: 'report', label: 'Report', icon: FileDown },
  ];

  const handleNavClick = (pageId) => {
    setActivePage(pageId);
    setMobileMenuOpen(false);
  };

  return (
    <header className="sticky top-0 z-40 w-full border-b border-slate-200 dark:border-slate-800/90 bg-white/95 dark:bg-[#0d131f]/95 backdrop-blur-md">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-2">
        {/* Left: Brand */}
        <div className="flex items-center gap-3 cursor-pointer shrink-0" onClick={() => handleNavClick('landing')}>
          <div className="w-9 h-9 rounded-xl bg-gradient-to-tr from-green-700 via-green-600 to-rose-600 flex items-center justify-center shadow-md shadow-green-700/20 text-white">
            <Activity className="w-5 h-5" />
          </div>
          <div className="hidden sm:block">
            <div className="flex items-center gap-1.5">
              <span className="font-extrabold text-base tracking-tight text-slate-900 dark:text-white">
                Onco<span className="text-green-600 dark:text-green-500">Bench</span>
              </span>
              <span className="text-[9px] font-bold uppercase tracking-wider px-1.5 py-0.5 rounded bg-green-50 text-green-700 dark:bg-green-950/60 dark:text-green-300 border border-green-200 dark:border-green-900">
                Clinical Oncology
              </span>
            </div>
            <p className="text-[10px] text-slate-500 dark:text-slate-400 font-medium leading-none">Pathology & ML Diagnostic Benchmark</p>
          </div>
        </div>

        {/* Center-Left: Dataset Cohort Switcher */}
        <div className="relative shrink-0">
          <button
            onClick={() => setDropdownOpen(!dropdownOpen)}
            className="flex items-center gap-1.5 sm:gap-2 px-2.5 sm:px-3 py-1.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 hover:bg-slate-100 dark:hover:bg-slate-700 text-slate-800 dark:text-slate-200 text-xs font-semibold transition-all shadow-sm"
          >
            <Database className="w-3.5 h-3.5 text-green-600 dark:text-green-500" />
            <span className="hidden md:inline text-slate-500">Cohort:</span>
            <span className="text-green-700 dark:text-green-400 font-bold max-w-[110px] sm:max-w-[150px] truncate text-xs">
              {currentDataset ? currentDataset.name : 'Cohort'}
            </span>
            <ChevronDown className="w-3 h-3 text-slate-400" />
          </button>

          {dropdownOpen && (
            <div
              className="absolute left-0 mt-2 w-80 rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 shadow-2xl p-2 z-50 animate-in fade-in zoom-in-95 duration-150"
              onMouseLeave={() => setDropdownOpen(false)}
            >
              <div className="px-2 py-1.5 text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
                Select Diagnostic Cohort
              </div>
              <div className="space-y-1">
                {datasets.map(d => (
                  <button
                    key={d.id}
                    onClick={() => {
                      setSelectedDatasetId(d.id);
                      setDropdownOpen(false);
                    }}
                    className={`w-full text-left px-3 py-2 rounded-lg text-xs flex items-center justify-between transition-colors ${
                      d.id === selectedDatasetId
                        ? 'bg-green-50 dark:bg-green-950/60 text-green-900 dark:text-green-300 font-semibold'
                        : 'hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-700 dark:text-slate-300'
                    }`}
                  >
                    <div>
                      <div className="font-medium">{d.name}</div>
                      <div className="text-[10px] text-slate-400">
                        {d.n_rows.toLocaleString()} specimens • {d.task_type}
                      </div>
                    </div>
                    {d.id === selectedDatasetId && (
                      <CheckCircle className="w-4 h-4 text-green-600 shrink-0" />
                    )}
                  </button>
                ))}
              </div>

              <div className="mt-2 pt-2 border-t border-slate-100 dark:border-slate-800">
                <button
                  onClick={() => {
                    setDropdownOpen(false);
                    handleNavClick('eda');
                  }}
                  className="w-full text-center py-1.5 text-xs font-semibold text-green-600 dark:text-green-400 hover:underline"
                >
                  + Upload Custom Biopsy CSV
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Center: Desktop Navigation Bar */}
        <nav className="hidden lg:flex items-center gap-1">
          {navLinks.map(link => {
            const Icon = link.icon;
            const isActive = activePage === link.id;
            return (
              <button
                key={link.id}
                onClick={() => handleNavClick(link.id)}
                className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                  isActive
                    ? 'bg-green-700 text-white shadow-sm'
                    : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white hover:bg-slate-100 dark:hover:bg-slate-800'
                }`}
              >
                <Icon className={`w-3.5 h-3.5 ${isActive ? 'text-white' : 'text-slate-400'}`} />
                <span>{link.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Right controls */}
        <div className="flex items-center gap-2">
          {/* Quick Search / Command Palette Button */}
          <button
            onClick={onOpenCommandPalette}
            className="hidden sm:flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-100/70 dark:bg-slate-800/70 text-slate-500 hover:text-slate-800 dark:hover:text-slate-200 text-xs transition-colors"
          >
            <Search className="w-3.5 h-3.5" />
            <span className="hidden xl:inline">Search</span>
            <kbd className="text-[10px] font-mono px-1 rounded bg-white dark:bg-slate-700 border border-slate-200 dark:border-slate-600">
              Ctrl+K
            </kbd>
          </button>

          {/* Quick Benchmark CTA */}
          <button
            onClick={() => handleNavClick('training')}
            className="hidden sm:flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-green-700 hover:bg-green-800 text-white text-xs font-semibold shadow-sm transition-all hover:scale-[1.02] active:scale-[0.98]"
          >
            <Play className="w-3.5 h-3.5 fill-current" />
            <span>Benchmark</span>
          </button>

          {/* Theme toggle */}
          <button
            onClick={toggleTheme}
            className="p-1.5 sm:p-2 rounded-lg border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors"
            title="Toggle Dark/Light Mode"
            aria-label="Toggle theme"
          >
            {theme === 'dark' ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
          </button>

          {/* Mobile menu toggle */}
          <button
            onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
            className="lg:hidden p-1.5 sm:p-2 rounded-lg border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors"
            aria-label="Toggle navigation menu"
          >
            {mobileMenuOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
          </button>
        </div>
      </div>

      {/* Mobile Navigation Dropdown Drawer */}
      {mobileMenuOpen && (
        <div className="lg:hidden border-t border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 px-4 py-3 space-y-1 shadow-xl animate-in slide-in-from-top-2 duration-150">
          <div className="text-[10px] font-bold uppercase tracking-wider text-slate-400 px-2 py-1">
            Navigate Platform
          </div>
          {navLinks.map(link => {
            const Icon = link.icon;
            const isActive = activePage === link.id;
            return (
              <button
                key={link.id}
                onClick={() => handleNavClick(link.id)}
                className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-xl text-xs font-semibold transition-all ${
                  isActive
                    ? 'bg-green-700 text-white'
                    : 'text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800'
                }`}
              >
                <Icon className={`w-4 h-4 ${isActive ? 'text-white' : 'text-slate-400'}`} />
                <span>{link.label}</span>
              </button>
            );
          })}

          <div className="pt-2 border-t border-slate-100 dark:border-slate-800 flex items-center justify-between text-xs px-2 text-slate-500">
            <span>OncoBench AI v1.0</span>
            <span className="text-emerald-600 font-semibold">ResNet-50 • ViT • AutoML</span>
          </div>
        </div>
      )}
    </header>
  );
}
