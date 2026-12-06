/**
 * API client for HyperBench AI.
 */
const API_BASE = '/api';

export async function fetchJson(endpoint, options = {}) {
  const res = await fetch(`${API_BASE}${endpoint}`, {
    headers: {
      'Content-Type': 'application/json',
      ...options.headers,
    },
    ...options,
  });

  if (!res.ok) {
    let errorDetail = res.statusText;
    try {
      const err = await res.json();
      errorDetail = err.detail || errorDetail;
    } catch (_) {}
    throw new Error(errorDetail || `Request failed with status ${res.status}`);
  }

  return res.json();
}

export const api = {
  // Datasets
  getDatasets: () => fetchJson('/datasets'),
  getDatasetEDA: (datasetId) => fetchJson(`/datasets/${datasetId}/eda`),
  getDatasetDrift: (datasetId) => fetchJson(`/datasets/${datasetId}/drift`),
  uploadDataset: async (formData) => {
    const res = await fetch(`${API_BASE}/datasets/upload`, {
      method: 'POST',
      body: formData,
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || 'Upload failed');
    }
    return res.json();
  },

  // Training & Streaming
  startTraining: (payload) => fetchJson('/training/start', {
    method: 'POST',
    body: JSON.stringify(payload),
  }),
  getTrainingStatus: (experimentId) => fetchJson(`/training/status/${experimentId}`),

  // Experiments & Dashboards
  getExperiments: () => fetchJson('/experiments'),
  getExperimentDetail: (experimentId) => fetchJson(`/experiments/${experimentId}`),
  getComparisonDashboard: (experimentId) => fetchJson(`/experiments/${experimentId}/dashboard`),

  // Models & Explainability
  getModelDetails: (modelRunId) => fetchJson(`/models/${modelRunId}`),
  getModelCodeExport: (modelRunId) => fetchJson(`/models/${modelRunId}/code-export`),
  getSearchSpaces: () => fetchJson('/models/search-spaces'),
  downloadModelUrl: (modelRunId) => `${API_BASE}/models/${modelRunId}/download`,

  // Prediction Studio
  runPrediction: (payload) => fetchJson('/predict', {
    method: 'POST',
    body: JSON.stringify(payload),
  }),
  getSampleInputRow: (datasetId) => fetchJson(`/predict/sample/${datasetId}`),
  getBiopsyPresets: () => fetchJson('/predict/presets'),
  getDLBenchmarks: () => fetchJson('/predict/dl-benchmarks'),
  predictImage: async (formData) => {
    const res = await fetch(`${API_BASE}/predict/image`, {
      method: 'POST',
      body: formData,
    });
    if (!res.ok) {
      let errorDetail = res.statusText;
      try {
        const err = await res.json();
        errorDetail = err.detail || errorDetail;
      } catch (_) {}
      throw new Error(errorDetail || `Image analysis failed with status ${res.status}`);
    }
    return res.json();
  },

  // Exports
  getExportCSVUrl: (experimentId) => `${API_BASE}/export/${experimentId}/csv`,
  getExportJSONUrl: (experimentId) => `${API_BASE}/export/${experimentId}/json`,
};
