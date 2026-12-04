// main.js - Client side logic for HistopathoVision AI Web Application

let currentSelectedSample = null;
let currentSelectedFile = null;
let currentModelChoice = 'vit';
let currentPredictionData = null;

document.addEventListener('DOMContentLoaded', () => {
  loadSampleGallery();
  loadBenchmarkMetrics();
  setupDropzone();
});

// Tab Navigation
function switchTab(tabId) {
  document.querySelectorAll('.tab-content').forEach(el => el.style.display = 'none');
  document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));

  const activeContent = document.getElementById(`tab-${tabId}`);
  if (activeContent) activeContent.style.display = 'block';

  const activeBtn = document.getElementById(`tab-${tabId}-btn`);
  if (activeBtn) activeBtn.classList.add('active');
}

// Model Card Selection
function onModelChange(modelKey) {
  currentModelChoice = modelKey;
  document.querySelectorAll('.model-card').forEach(card => card.classList.remove('selected'));
  const card = document.getElementById(`card-${modelKey}`);
  if (card) card.classList.add('selected');

  // If results are already showing, rerun prediction with the new model
  if (currentSelectedSample || currentSelectedFile) {
    triggerAnalysis();
  }
}

// Drag & Drop Setup
function setupDropzone() {
  const dropzone = document.getElementById('drop-zone');
  const fileInput = document.getElementById('file-input');

  dropzone.addEventListener('click', () => fileInput.click());

  dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzone.classList.add('dragover');
  });

  dropzone.addEventListener('dragleave', () => {
    dropzone.classList.remove('dragover');
  });

  dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    if (e.dataTransfer.files.length > 0) {
      handleFileSelected(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
      handleFileSelected(e.target.files[0]);
    }
  });
}

function handleFileSelected(file) {
  currentSelectedFile = file;
  currentSelectedSample = null;
  document.querySelectorAll('.sample-thumbnail-card').forEach(c => c.classList.remove('active'));

  const promptText = document.querySelector('.dropzone-prompt');
  if (promptText) {
    promptText.innerHTML = `Selected: <strong>${file.name}</strong> (${(file.size / 1024).toFixed(1)} KB)`;
  }

  // Auto trigger
  triggerAnalysis();
}

// Load Samples Gallery
async function loadSampleGallery() {
  const container = document.getElementById('samples-grid');
  try {
    const res = await fetch('/api/samples');
    const data = await res.json();
    if (!data.samples || data.samples.length === 0) {
      container.innerHTML = '<div style="font-size:0.8rem; color:var(--text-sub);">No sample images available</div>';
      return;
    }

    container.innerHTML = '';
    data.samples.slice(0, 8).forEach(sample => {
      const card = document.createElement('div');
      card.className = 'sample-thumbnail-card';
      card.innerHTML = `
        <img src="${sample.url}" alt="${sample.label}">
        <div class="sample-label ${sample.type}">${sample.label}</div>
      `;
      card.onclick = () => selectSample(sample.filename, card);
      container.appendChild(card);
    });
  } catch (err) {
    console.error('Failed to load samples:', err);
    container.innerHTML = '<div style="font-size:0.8rem; color:var(--text-sub);">Failed loading samples</div>';
  }
}

function selectSample(filename, cardElement) {
  currentSelectedSample = filename;
  currentSelectedFile = null;

  document.querySelectorAll('.sample-thumbnail-card').forEach(c => c.classList.remove('active'));
  if (cardElement) cardElement.classList.add('active');

  const promptText = document.querySelector('.dropzone-prompt');
  if (promptText) {
    promptText.innerHTML = `Loaded sample: <strong>${filename}</strong>`;
  }

  // Auto run inference
  triggerAnalysis();
}

// Run Inference and Explainability
async function triggerAnalysis() {
  if (!currentSelectedSample && !currentSelectedFile) {
    alert('Please upload a histopathology image patch or select one of the benchmark samples.');
    return;
  }

  const statusTag = document.getElementById('status-tag');
  const btnAnalyze = document.getElementById('btn-analyze');
  const placeholder = document.getElementById('results-placeholder');
  const display = document.getElementById('results-display');

  statusTag.innerText = 'Analyzing...';
  statusTag.style.background = 'rgba(99, 102, 241, 0.2)';
  statusTag.style.color = '#c7d2fe';
  btnAnalyze.disabled = true;
  btnAnalyze.innerText = 'Extracting Features & Computing Attention...';

  const formData = new FormData();
  formData.append('model_choice', currentModelChoice);

  if (currentSelectedSample) {
    formData.append('sample_name', currentSelectedSample);
  } else if (currentSelectedFile) {
    formData.append('image', currentSelectedFile);
  }

  try {
    const res = await fetch('/api/predict', {
      method: 'POST',
      body: formData
    });

    const data = await res.json();
    if (data.error) {
      alert(`Inference Error: ${data.error}`);
      return;
    }

    currentPredictionData = data;
    renderResults(data);
    placeholder.style.display = 'none';
    display.style.display = 'block';

    statusTag.innerText = 'Inference Complete';
    statusTag.style.background = 'rgba(16, 185, 129, 0.2)';
    statusTag.style.color = '#6ee7b7';
  } catch (err) {
    console.error('Prediction failed:', err);
    alert('Error running inference. Please verify backend server is active.');
  } finally {
    btnAnalyze.disabled = false;
    btnAnalyze.innerHTML = `
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83"/></svg>
      Run Neural Inference & Explainability
    `;
  }
}

// Render Results on the Dashboard
function renderResults(data) {
  const isMal = (data.raw_class === 'Malignant') || data.predicted_class.toLowerCase().includes('malignant');
  const classEl = document.getElementById('result-class');
  classEl.innerText = isMal ? 'MALIGNANT (TCGA-BRCA Tumor)' : 'BENIGN (TCGA-BRCA Normal)';
  classEl.className = `pred-class ${isMal ? 'malignant' : 'benign'}`;

  document.getElementById('result-model').innerText = data.model_used;

  const confBadge = document.getElementById('conf-badge');
  confBadge.className = `confidence-circle ${isMal ? 'malignant' : 'benign'}`;
  document.getElementById('result-conf').innerText = `${data.confidence.toFixed(1)}%`;

  // Probabilities
  const pBenign = data.probabilities.Benign;
  const pMalignant = data.probabilities.Malignant;

  document.getElementById('prob-benign-val').innerText = `${pBenign.toFixed(1)}%`;
  document.getElementById('prob-malignant-val').innerText = `${pMalignant.toFixed(1)}%`;

  document.getElementById('meter-benign').style.width = `${pBenign}%`;
  document.getElementById('meter-malignant').style.width = `${pMalignant}%`;

  // Images & XAI
  document.getElementById('img-original').src = data.original_image;
  document.getElementById('img-explanation').src = data.explanation_image;

  document.getElementById('xai-title').innerText = data.explanation_method;
  document.getElementById('tag-method').innerText = currentModelChoice === 'vit' ? 'Attention Rollout' : 'Grad-CAM';

  const insightEl = document.getElementById('insight-text');
  if (isMal) {
    insightEl.innerHTML = `<strong>Malignant Focus:</strong> The model highlights regions of high cellular density, pleomorphic hyperchromatic nuclei, and architectural disruption characteristic of invasive carcinoma.`;
  } else {
    insightEl.innerHTML = `<strong>Benign Focus:</strong> The model identifies preserved ductal architecture, uniform nuclear morphology, and intact myoepithelial stroma indicating non-invasive breast tissue.`;
  }
}

// View Mode Toggles
function setViewMode(mode) {
  document.querySelectorAll('.xai-toggle-btns .btn-sm').forEach(btn => btn.classList.remove('active'));
  const btn = document.getElementById(`btn-view-${mode}`);
  if (btn) btn.classList.add('active');

  const origFrame = document.getElementById('frame-orig');
  const xaiFrame = document.getElementById('frame-xai');

  if (mode === 'overlay') {
    origFrame.style.display = 'none';
    xaiFrame.style.display = 'block';
  } else if (mode === 'original') {
    origFrame.style.display = 'block';
    xaiFrame.style.display = 'none';
  } else if (mode === 'both') {
    origFrame.style.display = 'block';
    xaiFrame.style.display = 'block';
  }
}

// Load Benchmark Metrics
async function loadBenchmarkMetrics() {
  const tbody = document.getElementById('benchmark-tbody');
  try {
    const res = await fetch('/api/metrics');
    const data = await res.json();
    if (!data.metrics || Object.keys(data.metrics).length === 0) {
      // Fallback display if evaluation runs simultaneously
      return;
    }

    tbody.innerHTML = '';
    const typeMap = {
      'Baseline CNN': 'Convolutional (Benchmark)',
      'ResNet-50': 'Residual CNN (Transfer)',
      'Vision Transformer (ViT)': 'Self-Attention (ViT-B/16)'
    };

    for (const [modelName, m] of Object.entries(data.metrics)) {
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td><strong>${modelName}</strong></td>
        <td><span class="model-tag">${typeMap[modelName] || 'Deep Learning'}</span></td>
        <td><strong>${(m.accuracy * 100).toFixed(2)}%</strong></td>
        <td>${(m.precision * 100).toFixed(2)}%</td>
        <td>${(m.recall * 100).toFixed(2)}%</td>
        <td>${(m.specificity * 100).toFixed(2)}%</td>
        <td><strong>${m.f1_score.toFixed(4)}</strong></td>
        <td><strong>${m.roc_auc.toFixed(4)}</strong></td>
        <td>${m.avg_latency_ms.toFixed(1)} ms</td>
        <td>${(m.total_parameters / 1e6).toFixed(1)}M</td>
      `;
      tbody.appendChild(tr);
    }
  } catch (err) {
    console.error('Failed to load benchmark metrics:', err);
  }
}
