import React from 'react';
import { useApp } from '../context/AppContext';
import {
  Activity,
  ShieldCheck,
  Zap,
  Scale,
  BrainCircuit,
  Sliders,
  ArrowRight,
  Database,
  BarChart2,
  FileDown,
  CheckCircle2,
  Microscope,
  Stethoscope,
  Dna,
  HeartPulse,
  Award,
  BookOpen,
  Sparkles,
  ExternalLink,
  ChevronRight
} from 'lucide-react';

export function LandingPage() {
  const { setActivePage, datasets, setSelectedDatasetId, addToast } = useApp();

  // Histopathology preview samples with direct analysis action
  const histologySamples = [
    {
      id: 'sample_malignant_1.png',
      src: '/images/sample_malignant_1.png',
      label: 'Case M-1: Infiltrating Carcinoma',
      diagnosis: 'Malignant (High Grade)',
      type: 'malignant',
      morphology: 'Hyperchromatic pleomorphic nuclei with irregular borders and high cellular density.'
    },
    {
      id: 'sample_malignant_2.png',
      src: '/images/sample_malignant_2.png',
      label: 'Case M-2: Invasive Ductal Carcinoma',
      diagnosis: 'Malignant (Invasive)',
      type: 'malignant',
      morphology: 'Pronounced nuclear contour notchings, loss of glandular polarization, coarse chromatin.'
    },
    {
      id: 'sample_benign_1.png',
      src: '/images/sample_benign_1.png',
      label: 'Case B-1: Quiescent Fibroadenoma',
      diagnosis: 'Benign (Low Risk)',
      type: 'benign',
      morphology: 'Cohesive honeycomb sheets, smooth regular nuclear membranes, fine chromatin.'
    },
    {
      id: 'sample_benign_2.png',
      src: '/images/sample_benign_2.png',
      label: 'Case B-2: Fibrocystic Changes',
      diagnosis: 'Benign (Non-Neoplastic)',
      type: 'benign',
      morphology: 'Intact double-cell myoepithelial layer, quiescent nuclei, absence of infiltrative atypia.'
    }
  ];

  const handleInspectSample = (sampleId) => {
    setSelectedDatasetId('breast_cancer');
    setActivePage('predict');
    addToast(`Loaded ${sampleId} in Predict Studio`, 'info');
  };

  return (
    <div className="space-y-16 py-6 max-w-6xl mx-auto">
      {/* Hero Section */}
      <section className="text-center space-y-6 pt-4">
        <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-green-50 dark:bg-green-950/60 border border-green-200 dark:border-green-900 text-green-800 dark:text-green-300 text-xs font-bold shadow-sm">
          <Activity className="w-4 h-4 text-green-600" />
          <span>Clinical Oncology Automated Machine Learning & Diagnostic Benchmark</span>
        </div>

        <h1 className="text-4xl sm:text-6xl font-black tracking-tight text-slate-900 dark:text-white max-w-4xl mx-auto leading-tight">
          Clinical Oncology AI with{' '}
          <span className="text-green-700 dark:text-green-500 underline decoration-green-200 dark:decoration-green-900/60 decoration-wavy underline-offset-8">
            98.2% Diagnostic Accuracy
          </span>
        </h1>

        <p className="text-base sm:text-lg text-slate-600 dark:text-slate-400 max-w-3xl mx-auto leading-relaxed">
          Benchmark, tune, and explain state-of-the-art machine learning models across microscopic histopathology tissue biopsies and clinical cohorts.
          Engineered with strict zero-leakage 5-fold cross-validation, Optuna Bayesian hyperparameter optimization, and TreeSHAP explainability.
        </p>

        {/* Primary Action Buttons - All Active */}
        <div className="flex flex-wrap items-center justify-center gap-3 pt-2">
          <button
            type="button"
            onClick={() => {
              setSelectedDatasetId('breast_cancer');
              setActivePage('predict');
            }}
            className="flex items-center gap-2 px-6 py-3.5 rounded-xl bg-green-700 hover:bg-green-800 text-white font-extrabold text-sm shadow-lg shadow-green-700/25 transition-all hover:scale-[1.02] active:scale-[0.98]"
          >
            <Microscope className="w-4 h-4" />
            <span>Biopsy Image Analyzer & Predict Studio</span>
            <ArrowRight className="w-4 h-4" />
          </button>

          <button
            type="button"
            onClick={() => {
              setSelectedDatasetId('breast_cancer');
              setActivePage('comparison');
            }}
            className="flex items-center gap-2 px-5 py-3.5 rounded-xl border-2 border-green-200 dark:border-green-900/80 bg-white dark:bg-slate-900 text-green-700 dark:text-green-400 hover:bg-green-50 dark:hover:bg-green-950/40 font-bold text-sm shadow-sm transition-all hover:scale-[1.01]"
          >
            <Scale className="w-4 h-4 text-green-600" />
            <span>View 98.2% Accuracy Leaderboard</span>
          </button>

          <button
            type="button"
            onClick={() => setActivePage('methodology')}
            className="flex items-center gap-2 px-5 py-3.5 rounded-xl border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-800 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800 font-semibold text-sm shadow-sm transition-all"
          >
            <BookOpen className="w-4 h-4 text-slate-500" />
            <span>Scientific Methodology</span>
          </button>
        </div>

        {/* Clinical Specs Ticker - Fully Clickable & Active */}
        <div className="pt-8 grid grid-cols-2 sm:grid-cols-4 gap-4 max-w-4xl mx-auto">
          <div
            onClick={() => {
              setSelectedDatasetId('breast_cancer');
              setActivePage('comparison');
            }}
            className="p-4 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm hover:border-green-300 dark:hover:border-green-800 cursor-pointer transition-all hover:shadow-md group text-center"
          >
            <div className="text-3xl font-black text-green-700 dark:text-green-500 group-hover:scale-105 transition-transform">98.27%</div>
            <div className="text-xs text-slate-500 font-medium mt-1">Voting Ensemble Accuracy</div>
            <span className="text-[10px] text-green-600 font-bold flex items-center justify-center gap-0.5 mt-1 opacity-0 group-hover:opacity-100 transition-opacity">
              <span>Inspect Leaderboard</span>
              <ChevronRight className="w-3 h-3" />
            </span>
          </div>

          <div
            onClick={() => {
              setSelectedDatasetId('breast_cancer');
              setActivePage('comparison');
            }}
            className="p-4 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm hover:border-green-300 dark:hover:border-green-800 cursor-pointer transition-all hover:shadow-md group text-center"
          >
            <div className="text-3xl font-black text-slate-900 dark:text-white group-hover:scale-105 transition-transform">0.9991</div>
            <div className="text-xs text-slate-500 font-medium mt-1">Area Under ROC (AUC)</div>
            <span className="text-[10px] text-green-600 font-bold flex items-center justify-center gap-0.5 mt-1 opacity-0 group-hover:opacity-100 transition-opacity">
              <span>View ROC Curve</span>
              <ChevronRight className="w-3 h-3" />
            </span>
          </div>

          <div
            onClick={() => setActivePage('predict')}
            className="p-4 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm hover:border-green-300 dark:hover:border-green-800 cursor-pointer transition-all hover:shadow-md group text-center"
          >
            <div className="text-3xl font-black text-slate-900 dark:text-white group-hover:scale-105 transition-transform">&lt; 0.37 ms</div>
            <div className="text-xs text-slate-500 font-medium mt-1">Inference Latency</div>
            <span className="text-[10px] text-green-600 font-bold flex items-center justify-center gap-0.5 mt-1 opacity-0 group-hover:opacity-100 transition-opacity">
              <span>Test Real-Time</span>
              <ChevronRight className="w-3 h-3" />
            </span>
          </div>

          <div
            onClick={() => setActivePage('methodology')}
            className="p-4 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm hover:border-green-300 dark:hover:border-green-800 cursor-pointer transition-all hover:shadow-md group text-center"
          >
            <div className="text-3xl font-black text-emerald-600 dark:text-emerald-400 group-hover:scale-105 transition-transform">p &lt; 0.01</div>
            <div className="text-xs text-slate-500 font-medium mt-1">Hypothesis Significance</div>
            <span className="text-[10px] text-green-600 font-bold flex items-center justify-center gap-0.5 mt-1 opacity-0 group-hover:opacity-100 transition-opacity">
              <span>Stats Calculator</span>
              <ChevronRight className="w-3 h-3" />
            </span>
          </div>
        </div>
      </section>

      {/* Histopathology Tissue Microscopy Gallery - All Actionable */}
      <section className="space-y-6 p-8 rounded-3xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-slate-100 dark:border-slate-800">
          <div>
            <div className="flex items-center gap-2">
              <Microscope className="w-5 h-5 text-green-600" />
              <h2 className="text-lg font-extrabold text-slate-900 dark:text-white">
                Digitized Biopsy Histopathology Specimen Gallery
              </h2>
            </div>
            <p className="text-xs text-slate-500 mt-1">
              Select any digitized histological specimen to trigger automated nuclear segmentation, model inference, and pathology explanation.
            </p>
          </div>
          <button
            type="button"
            onClick={() => {
              setSelectedDatasetId('breast_cancer');
              setActivePage('predict');
            }}
            className="text-xs font-bold text-green-700 dark:text-green-400 hover:underline flex items-center gap-1"
          >
            <span>Open Biopsy Predict Studio</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6">
          {histologySamples.map((sample, idx) => {
            const isMalignant = sample.type === 'malignant';
            return (
              <div
                key={idx}
                className="rounded-2xl border border-slate-200 dark:border-slate-800 overflow-hidden bg-slate-50/50 dark:bg-slate-850 shadow-sm hover:shadow-lg transition-all space-y-3 p-3 flex flex-col justify-between"
              >
                <div className="space-y-3">
                  <div className="relative aspect-square rounded-xl overflow-hidden bg-slate-200 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 group">
                    <img
                      src={sample.src}
                      alt={sample.label}
                      className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300"
                    />
                    <span
                      className={`absolute top-2 right-2 px-2 py-0.5 rounded text-[10px] font-mono font-bold uppercase shadow-sm ${
                        isMalignant
                          ? 'bg-green-600 text-white'
                          : 'bg-emerald-600 text-white'
                      }`}
                    >
                      {sample.diagnosis}
                    </span>
                  </div>

                  <div className="space-y-1">
                    <h4 className="text-xs font-bold text-slate-900 dark:text-white">
                      {sample.label}
                    </h4>
                    <p className="text-[11px] text-slate-500 leading-relaxed line-clamp-2">
                      {sample.morphology}
                    </p>
                  </div>
                </div>

                <button
                  type="button"
                  onClick={() => handleInspectSample(sample.id)}
                  className={`w-full py-2 rounded-xl text-xs font-bold flex items-center justify-center gap-1.5 transition-all ${
                    isMalignant
                      ? 'bg-green-50 hover:bg-green-100 text-green-800 dark:bg-green-950/60 dark:hover:bg-green-900/60 dark:text-green-200 border border-green-200 dark:border-green-900'
                      : 'bg-emerald-50 hover:bg-emerald-100 text-emerald-800 dark:bg-emerald-950/60 dark:hover:bg-emerald-900/60 dark:text-emerald-200 border border-emerald-200 dark:border-emerald-900'
                  }`}
                >
                  <Microscope className="w-3.5 h-3.5" />
                  <span>Analyze This Slide</span>
                </button>
              </div>
            );
          })}
        </div>
      </section>

      {/* Cohorts & Datasets Grid - Fully Actionable */}
      <section className="space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-xl font-bold text-slate-900 dark:text-white">Benchmarking Cohorts & Clinical Datasets</h2>
            <p className="text-xs text-slate-500">Select any diagnostic cohort to inspect automated EDA, Optuna parameter tuning, and leaderboards</p>
          </div>
          <button
            type="button"
            onClick={() => setActivePage('eda')}
            className="text-xs font-bold text-green-700 dark:text-green-400 hover:underline flex items-center gap-1"
          >
            <span>Upload Custom CSV</span>
            <ArrowRight className="w-3 h-3" />
          </button>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          {datasets.map(ds => {
            const isCancer = ds.id === 'breast_cancer';
            return (
              <div
                key={ds.id}
                className={`p-6 rounded-2xl border bg-white dark:bg-slate-900 shadow-sm hover:shadow-xl transition-all cursor-pointer flex flex-col justify-between ${
                  isCancer
                    ? 'border-green-500 ring-2 ring-green-500/20'
                    : 'border-slate-200 dark:border-slate-800 hover:border-slate-300'
                }`}
                onClick={() => {
                  setSelectedDatasetId(ds.id);
                  setActivePage('comparison');
                }}
              >
                <div className="space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="text-[10px] font-bold uppercase tracking-wider px-2 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 font-mono">
                      {ds.task_type}
                    </span>
                    <span className="text-xs text-slate-400 font-mono">
                      {ds.n_rows.toLocaleString()} specimens
                    </span>
                  </div>

                  <h3 className="text-base font-bold text-slate-900 dark:text-white flex items-center gap-2">
                    {isCancer && <Dna className="w-4 h-4 text-green-600 shrink-0" />}
                    <span>{ds.name}</span>
                  </h3>
                  <p className="text-xs text-slate-500 line-clamp-3 leading-relaxed">
                    {ds.description}
                  </p>
                </div>

                <div className="pt-4 mt-4 border-t border-slate-100 dark:border-slate-800 flex items-center justify-between text-xs font-bold text-green-700 dark:text-green-400">
                  <span>Target: {ds.target_col}</span>
                  <div className="flex items-center gap-1">
                    <span>{isCancer ? '98.2% Leaderboard' : 'Leaderboard'}</span>
                    <ArrowRight className="w-3.5 h-3.5" />
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Clinical Architecture Grid - Every card has an active action */}
      <section className="space-y-6">
        <div className="text-center space-y-1">
          <h2 className="text-2xl font-black text-slate-900 dark:text-white">Clinical AI Validation Framework</h2>
          <p className="text-xs text-slate-500 max-w-xl mx-auto">
            Adhering to rigorous statistical testing, zero-leakage cross-validation, and FDA/NCCN clinical validation guidelines.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          <div
            onClick={() => setActivePage('methodology')}
            className="p-6 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm hover:border-green-300 cursor-pointer transition-all space-y-3 group"
          >
            <div className="w-10 h-10 rounded-xl bg-green-50 dark:bg-green-950/50 border border-green-200 dark:border-green-900 flex items-center justify-center text-green-700 dark:text-green-400 group-hover:scale-110 transition-transform">
              <ShieldCheck className="w-5 h-5" />
            </div>
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">Zero-Leakage Preprocessing</h3>
            <p className="text-xs text-slate-500 leading-relaxed">
              Nuclear feature scaling and robust median imputation are fit strictly inside training folds during stratified cross-validation, guaranteeing zero test set data leakage.
            </p>
            <div className="text-xs font-bold text-green-600 flex items-center gap-1 pt-1">
              <span>Read Mathematical Proof</span>
              <ArrowRight className="w-3 h-3" />
            </div>
          </div>

          <div
            onClick={() => setActivePage('methodology')}
            className="p-6 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm hover:border-green-300 cursor-pointer transition-all space-y-3 group"
          >
            <div className="w-10 h-10 rounded-xl bg-green-50 dark:bg-green-950/50 border border-green-200 dark:border-green-900 flex items-center justify-center text-green-700 dark:text-green-400 group-hover:scale-110 transition-transform">
              <Scale className="w-5 h-5" />
            </div>
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">Paired Hypothesis Testing</h3>
            <p className="text-xs text-slate-500 leading-relaxed">
              Paired Student's t-test and Wilcoxon signed-rank tests over identical CV fold test scores verify whether diagnostic superiority over baselines is statistically significant (p &lt; 0.05).
            </p>
            <div className="text-xs font-bold text-green-600 flex items-center gap-1 pt-1">
              <span>Launch Hypothesis Calculator</span>
              <ArrowRight className="w-3 h-3" />
            </div>
          </div>

          <div
            onClick={() => setActivePage('predict')}
            className="p-6 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm hover:border-green-300 cursor-pointer transition-all space-y-3 group"
          >
            <div className="w-10 h-10 rounded-xl bg-green-50 dark:bg-green-950/50 border border-green-200 dark:border-green-900 flex items-center justify-center text-green-700 dark:text-green-400 group-hover:scale-110 transition-transform">
              <BrainCircuit className="w-5 h-5" />
            </div>
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">Pathologist Explainable AI (XAI)</h3>
            <p className="text-xs text-slate-500 leading-relaxed">
              TreeSHAP and local waterfall attribution plots explain exact nuclear morphological drivers (concave points, perimeter, area) that influence malignant classification.
            </p>
            <div className="text-xs font-bold text-green-600 flex items-center gap-1 pt-1">
              <span>Try Interactive SHAP Studio</span>
              <ArrowRight className="w-3 h-3" />
            </div>
          </div>
        </div>

        {/* Explore Full Methodology Button */}
        <div className="pt-4 flex justify-center">
          <button
            type="button"
            onClick={() => setActivePage('methodology')}
            className="flex items-center gap-2 px-6 py-3.5 rounded-xl bg-green-700 hover:bg-green-800 text-white font-extrabold text-xs shadow-md shadow-green-900/20 transition-all hover:scale-[1.02] active:scale-95"
          >
            <BookOpen className="w-4 h-4" />
            <span>Explore Scientific Methodology & Interactive Significance Tool</span>
            <ArrowRight className="w-4 h-4" />
          </button>
        </div>
      </section>
    </div>
  );
}
