// State management
let patientData = null;
// New constant for the backend URL
const BACKEND_URL = 'http://localhost:5000';
// New variable to maintain conversation history in the backend
// This ID is used to manage conversation context on the server side (memory)
let sessionId = 'session-' + Date.now() + '-' + Math.random().toString(36).substring(2, 9);

// NOTE: chatHistory is kept for clarity but is primarily managed by the backend (BioMistral memory)
let chatHistory = []; 

let currentInputs = {
  pregnancies: 1,
  glucose: 120,
  bloodPressure: 70,
  skinThickness: 20,
  insulin: 80,
  bmi: 25,
  pedigree: 0.5,
  age: 30
};

let featureChart = null;

// Initialize the application
function init() {
  setupEventListeners();
  syncInputs();
  updateFormValidation();
  setupChatListeners();
  setupModalListeners();
}

// Setup all event listeners
function setupEventListeners() {
  // Form submission
  document.getElementById('diabetesForm').addEventListener('submit', handlePrediction);
  
  // Reset button
  document.getElementById('resetBtn').addEventListener('click', resetForm);
  
  // Collapsible sections
  document.getElementById('modelToggle').addEventListener('click', () => toggleCollapsible('modelToggle', 'modelContent'));
  document.getElementById('resultsToggle').addEventListener('click', () => toggleCollapsible('resultsToggle', 'resultsContentInfo'));
  
  // Sync range sliders with number inputs
  const inputs = ['pregnancies', 'glucose', 'bloodPressure', 'skinThickness', 'insulin', 'bmi', 'pedigree', 'age'];
  
  inputs.forEach(input => {
    const rangeInput = document.getElementById(input);
    const numberInput = document.getElementById(`${input}-value`);
    
    rangeInput.addEventListener('input', (e) => {
      numberInput.value = e.target.value;
      currentInputs[input] = parseFloat(e.target.value);
      highlightConcerningValues(input, parseFloat(e.target.value));
    });
    
    numberInput.addEventListener('input', (e) => {
      let value = parseFloat(e.target.value);
      const min = parseFloat(e.target.min);
      const max = parseFloat(e.target.max);
      
      // Clamp value to valid range
      if (value < min) value = min;
      if (value > max) value = max;
      
      rangeInput.value = value;
      e.target.value = value;
      currentInputs[input] = value;
      highlightConcerningValues(input, value);
    });
  });
}

// Sync initial input values
function syncInputs() {
  Object.keys(currentInputs).forEach(key => {
    const rangeInput = document.getElementById(key);
    const numberInput = document.getElementById(`${key}-value`);
    
    if (rangeInput && numberInput) {
      rangeInput.value = currentInputs[key];
      numberInput.value = currentInputs[key];
    }
  });
}

// Highlight concerning values in real-time
function highlightConcerningValues(inputName, value) {
  const formGroup = document.getElementById(inputName).closest('.form-group');
  
  let isConcerning = false;
  
  switch(inputName) {
    case 'glucose':
      isConcerning = value > 140;
      break;
    case 'bmi':
      isConcerning = value > 30;
      break;
    case 'bloodPressure':
      isConcerning = value > 90;
      break;
    case 'insulin':
      isConcerning = value > 200;
      break;
    case 'pedigree':
      isConcerning = value > 1.0;
      break;
    case 'age':
      isConcerning = value > 45;
      break;
  }
  
  if (isConcerning) {
    formGroup.classList.add('warning');
  } else {
    formGroup.classList.remove('warning');
  }
}

// Form validation
function updateFormValidation() {
  const form = document.getElementById('diabetesForm');
  const isValid = form.checkValidity();
  document.getElementById('predictBtn').disabled = !isValid;
}

// Handle prediction
function handlePrediction(e) {
  e.preventDefault();
  
  const predictBtn = document.getElementById('predictBtn');
  const btnText = predictBtn.querySelector('.btn-text');
  const spinner = predictBtn.querySelector('.loading-spinner');
  
  // Show loading state
  predictBtn.disabled = true;
  btnText.style.display = 'none';
  spinner.style.display = 'inline-block';
  
  // Simulate prediction calculation
  setTimeout(() => {
    // This is where you would traditionally call a model API, but we use client-side rule-based logic here
    const prediction = calculatePrediction();
    
    // Merge prediction result with patient data for the LLM
    patientData = {
        ...currentInputs,
        hasDiabetes: prediction.hasDiabetes,
        prediction: prediction.hasDiabetes ? 1 : 0, // Add the 0/1 prediction key required by the backend
        riskScore: prediction.riskScore,
        riskLevel: prediction.riskLevel
    };
    
    displayResults(prediction);
    createFeatureChart();
    
    // Hide loading state
    btnText.style.display = 'inline';
    spinner.style.display = 'none';
    predictBtn.disabled = false;
    
    // Scroll to results
    document.getElementById('resultsCard').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }, 1500);
}

// Calculate prediction based on rules
function calculatePrediction() {
  let riskScore = 0;
  const riskFactors = [];
  
  // Glucose risk (30 points)
  if (currentInputs.glucose > 140) {
    riskScore += 30;
    riskFactors.push('Elevated glucose level (>' + currentInputs.glucose.toFixed(0) + ' mg/dL)');
  }
  
  // BMI risk (20 points)
  if (currentInputs.bmi > 30) {
    riskScore += 20;
    riskFactors.push('BMI indicates obesity (' + currentInputs.bmi.toFixed(1) + ')');
  } else if (currentInputs.bmi > 25) {
    riskScore += 10;
    riskFactors.push('BMI indicates overweight (' + currentInputs.bmi.toFixed(1) + ')');
  }
  
  // Age and Glucose combined risk (15 points)
  if (currentInputs.age > 45 && currentInputs.glucose > 120) {
    riskScore += 15;
    riskFactors.push('Age over 45 with elevated glucose');
  } else if (currentInputs.age > 45) {
    riskScore += 8;
    riskFactors.push('Age is a risk factor (' + currentInputs.age + ' years)');
  }
  
  // Diabetes Pedigree Function (15 points)
  if (currentInputs.pedigree > 1.0) {
    riskScore += 15;
    riskFactors.push('Strong family history of diabetes');
  } else if (currentInputs.pedigree > 0.5) {
    riskScore += 8;
    riskFactors.push('Moderate family history of diabetes');
  }
  
  // Blood Pressure risk (10 points)
  if (currentInputs.bloodPressure > 90) {
    riskScore += 10;
    riskFactors.push('Elevated blood pressure (' + currentInputs.bloodPressure + ' mm Hg)');
  } else if (currentInputs.bloodPressure > 80) {
    riskScore += 5;
    riskFactors.push('Slightly elevated blood pressure');
  }
  
  // Insulin risk (10 points)
  if (currentInputs.insulin > 200) {
    riskScore += 10;
    riskFactors.push('High insulin levels (' + currentInputs.insulin + ' mu U/ml)');
  }
  
  // Cap risk score at 100
  riskScore = Math.min(riskScore, 100);
  
  // Determine prediction
  const hasDiabetes = riskScore >= 60;
  const riskLevel = riskScore < 40 ? 'low' : riskScore < 60 ? 'medium' : 'high';
  
  return {
    hasDiabetes,
    riskScore,
    riskLevel,
    riskFactors
  };
}

// Display prediction results
function displayResults(prediction) {
  // Show compact prediction in left panel
  document.getElementById('predictionResult').style.display = 'block';
  
  // Also show full results at bottom
  document.getElementById('fullResultsSection').style.display = 'block';
  document.getElementById('placeholderCard').style.display = 'none';
  document.getElementById('resultsCard').style.display = 'block';
  document.getElementById('visualizationSection').style.display = 'block';
  
  const resultDisplay = document.getElementById('resultDisplay');
  const resultIcon = document.getElementById('resultIcon');
  const resultMessage = document.getElementById('resultMessage');
  const riskPercentage = document.getElementById('riskPercentage');
  const riskMeterFill = document.getElementById('riskMeterFill');
  const riskFactorsList = document.getElementById('riskFactorsList');
  const recommendationsList = document.getElementById('recommendationsList');
  
  // Clear previous classes
  resultDisplay.className = 'result-display';
  
  // Set result based on prediction
  if (prediction.hasDiabetes) {
    resultDisplay.classList.add('high-risk');
    resultIcon.textContent = '⚠️';
    resultMessage.textContent = 'High Risk - Diabetes Detected';
  } else {
    resultDisplay.classList.add('low-risk');
    resultIcon.textContent = '✅';
    resultMessage.textContent = 'Low Risk - No Diabetes Detected';
  }
  
  riskPercentage.textContent = prediction.riskScore + '% Risk Score';
  
  // Update risk meter
  riskMeterFill.style.width = prediction.riskScore + '%';
  
  // Display risk factors
  riskFactorsList.innerHTML = '';
  if (prediction.riskFactors.length > 0) {
    prediction.riskFactors.forEach(factor => {
      const li = document.createElement('li');
      li.textContent = factor;
      riskFactorsList.appendChild(li);
    });
    document.getElementById('riskFactors').style.display = 'block';
  } else {
    const li = document.createElement('li');
    li.textContent = 'No significant risk factors identified';
    li.style.borderColor = 'var(--success-green)';
    li.style.background = 'var(--color-bg-3)';
    riskFactorsList.appendChild(li);
  }
  
  // Display recommendations
  recommendationsList.innerHTML = '';
  const recommendations = prediction.hasDiabetes ? [
    'Consult with a healthcare provider immediately',
    'Get comprehensive diabetes screening (HbA1c, fasting glucose)',
    'Monitor blood glucose levels regularly',
    'Adopt a healthy diet low in refined sugars',
    'Increase physical activity (at least 150 minutes per week)',
    'Maintain a healthy weight through diet and exercise'
  ] : [
    'Maintain a healthy lifestyle',
    'Schedule regular health check-ups',
    'Continue balanced diet and regular exercise',
    'Monitor for any symptoms (excessive thirst, frequent urination)',
    'Stay aware of family history and genetic risk factors',
    'Keep BMI within healthy range (18.5-24.9)'
  ];
  
  recommendations.forEach(rec => {
    const li = document.createElement('li');
    li.textContent = rec;
    recommendationsList.appendChild(li);
  });
  
  // Update compact risk factors display
  const riskFactorsCompact = document.getElementById('riskFactorsCompact');
  if (prediction.riskFactors.length > 0) {
    riskFactorsCompact.innerHTML = '<strong>Key Factors:</strong> ' + prediction.riskFactors.slice(0, 2).join('; ');
  } else {
    riskFactorsCompact.innerHTML = '<strong>No significant risk factors</strong>';
  }
}

// Create feature comparison chart
function createFeatureChart() {
  const ctx = document.getElementById('featureChart');
  
  // Destroy existing chart if it exists
  if (featureChart) {
    featureChart.destroy();
  }
  
  // Normalize values for comparison
  const features = [
    { name: 'Pregnancies', value: currentInputs.pregnancies, max: 17, healthy: 5 },
    { name: 'Glucose', value: currentInputs.glucose, max: 200, healthy: 120 },
    { name: 'Blood Pressure', value: currentInputs.bloodPressure, max: 122, healthy: 75 },
    { name: 'Skin Thickness', value: currentInputs.skinThickness, max: 100, healthy: 25 },
    { name: 'Insulin', value: currentInputs.insulin, max: 846, healthy: 100 },
    { name: 'BMI', value: currentInputs.bmi, max: 70, healthy: 22 },
    { name: 'Pedigree', value: currentInputs.pedigree, max: 2.5, healthy: 0.5 },
    { name: 'Age', value: currentInputs.age, max: 120, healthy: 35 }
  ];
  
  // Determine colors based on risk
  const backgroundColors = features.map(f => {
    const isConcerning = 
      (f.name === 'Glucose' && f.value > 140) ||
      (f.name === 'BMI' && f.value > 30) ||
      (f.name === 'Blood Pressure' && f.value > 90) ||
      (f.name === 'Insulin' && f.value > 200) ||
      (f.name === 'Pedigree' && f.value > 1.0) ||
      (f.name === 'Age' && f.value > 45);
    
    return isConcerning ? 'rgba(239, 68, 68, 0.7)' : 'rgba(16, 185, 129, 0.7)';
  });
  
  featureChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: features.map(f => f.name),
      datasets: [
        {
          label: 'Your Values',
          data: features.map(f => f.value),
          backgroundColor: backgroundColors,
          borderColor: backgroundColors.map(c => c.replace('0.7', '1')),
          borderWidth: 2
        },
        {
          label: 'Healthy Reference',
          data: features.map(f => f.healthy),
          backgroundColor: 'rgba(59, 130, 246, 0.3)',
          borderColor: 'rgba(59, 130, 246, 1)',
          borderWidth: 2,
          borderDash: [5, 5]
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: true,
      plugins: {
        legend: {
          display: true,
          position: 'top',
          labels: {
            color: getComputedStyle(document.documentElement).getPropertyValue('--color-text').trim(),
            font: {
              size: 12
            }
          }
        },
        tooltip: {
          backgroundColor: 'rgba(0, 0, 0, 0.8)',
          titleColor: '#fff',
          bodyColor: '#fff',
          borderColor: '#fff',
          borderWidth: 1
        }
      },
      scales: {
        y: {
          beginAtZero: true,
          ticks: {
            color: getComputedStyle(document.documentElement).getPropertyValue('--color-text-secondary').trim()
          },
          grid: {
            color: 'rgba(0, 0, 0, 0.05)'
          }
        },
        x: {
          ticks: {
            color: getComputedStyle(document.documentElement).getPropertyValue('--color-text-secondary').trim()
          },
          grid: {
            display: false
          }
        }
      }
    }
  });
}

// Toggle collapsible sections
function toggleCollapsible(buttonId, contentId) {
  const button = document.getElementById(buttonId);
  const content = document.getElementById(contentId);
  
  button.classList.toggle('active');
  content.classList.toggle('active');
}

// Reset form to default values
function resetForm() {
  currentInputs = {
    pregnancies: 1,
    glucose: 120,
    bloodPressure: 70,
    skinThickness: 20,
    insulin: 80,
    bmi: 25,
    pedigree: 0.5,
    age: 30
  };
  
  syncInputs();
  
  // Remove all warning classes
  document.querySelectorAll('.form-group.warning').forEach(group => {
    group.classList.remove('warning');
  });
  
  // Hide results
  document.getElementById('predictionResult').style.display = 'none';
  document.getElementById('resultsCard').style.display = 'none';
  document.getElementById('placeholderCard').style.display = 'block';
  document.getElementById('visualizationSection').style.display = 'none';
  document.getElementById('fullResultsSection').style.display = 'none';
  patientData = null;
}

// =================================================================
// BIO-MISTRAL INTEGRATION - NEW ASYNC LOGIC
// =================================================================

// Setup chat listeners
function setupChatListeners() {
  const chatInput = document.getElementById('chatInput');
  const chatSendBtn = document.getElementById('chatSendBtn');
  const charCounter = document.getElementById('charCounter');
  
  // Character counter
  chatInput.addEventListener('input', () => {
    const length = chatInput.value.length;
    charCounter.textContent = `${length}/500`;
    if (length >= 450) {
      charCounter.style.color = 'var(--color-warning)';
    } else {
      charCounter.style.color = 'var(--color-text-secondary)';
    }
  });
  
  // Send message on click
  chatSendBtn.addEventListener('click', sendMessage);
  
  // Send message on Enter (but not Shift+Enter)
  chatInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });
  
  // Quick action buttons
  document.querySelectorAll('.action-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const action = btn.dataset.action;
      handleQuickAction(action);
    });
  });
}

// Setup modal listeners
function setupModalListeners() {
  // Hospital modal
  document.getElementById('closeHospitalModal').addEventListener('click', () => {
    closeModal('hospitalModal');
  });
  
  document.getElementById('searchHospitals').addEventListener('click', () => {
    const location = document.getElementById('locationInput').value;
    if (location) {
      // The old logic for searchHospitals just displays a hardcoded message.
      // We keep the old logic for now until a dedicated API endpoint is available.
      document.getElementById('hospitalGuidance').style.display = 'block';
    } else {
      alert('Please enter a location');
    }
  });
  
  // Report modal
  document.getElementById('closeReportModal').addEventListener('click', () => {
    closeModal('reportModal');
  });
  
  document.getElementById('downloadReportBtn').addEventListener('click', downloadReport);
  
  // Emergency modal
  document.getElementById('closeEmergencyModal').addEventListener('click', () => {
    closeModal('emergencyModal');
  });
  
  // Close modal on outside click
  document.querySelectorAll('.modal').forEach(modal => {
    modal.addEventListener('click', (e) => {
      if (e.target === modal) {
        closeModal(modal.id);
      }
    });
  });
}

// Send message (now calls the BioMistral backend API)
async function sendMessage() {
  const chatInput = document.getElementById('chatInput');
  const message = chatInput.value.trim();
  
  if (!message) return;
  
  addChatMessage(message, 'user'); // Show user message immediately
  chatInput.value = ''; // Clear input field
  document.getElementById('charCounter').textContent = '0/500';
  
  // Show typing indicator and disable input
  showTypingIndicator();
  chatInput.disabled = true;

  // Prepare patient data: use full patientData if prediction was run, otherwise use current inputs
  const dataToSend = patientData && patientData.prediction !== undefined ? patientData : {
      ...currentInputs,
      // Add a heuristic prediction and score if the user chats before running the assessment
      prediction: currentInputs.glucose > 140 || currentInputs.bmi > 30 ? 1 : 0,
      riskScore: calculatePrediction().riskScore
  };
  
  try {
    const response = await fetch(`${BACKEND_URL}/api/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            message: message,
            patientData: dataToSend,
            conversationId: sessionId
        })
    });

    // Hide typing indicator and enable input
    hideTypingIndicator();
    chatInput.disabled = false;

    if (response.ok) {
        const data = await response.json();
        addChatMessage(data.response, 'bot');
    } else {
        const errorData = await response.json().catch(() => ({}));
        addChatMessage(`Error connecting to the BioMistral Assistant. Status: ${response.status}. Please check the server console.`, 'bot');
        console.error('API Error:', errorData);
    }
    
  } catch (error) {
      // Handle connection error
      hideTypingIndicator();
      chatInput.disabled = false;
      addChatMessage('Connection Error: Could not reach the backend server at `http://localhost:5000`. Please ensure `backend_server.py` is running.', 'bot');
      console.error('Fetch Error:', error);
  }
}

// Add chat message
function addChatMessage(content, type) {
  const chatMessages = document.getElementById('chatMessages');
  const messageDiv = document.createElement('div');
  messageDiv.className = `chat-message ${type}-message`;
  
  const contentDiv = document.createElement('div');
  contentDiv.className = 'message-content';
  
  // Convert markdown-style formatting to HTML
  const formattedContent = content
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .split('\n')
    .map(line => {
      // Basic list item detection
      if (line.trim().startsWith('- ') || line.trim().match(/^\d+\.\s/)) {
        return `<li>${line.trim().replace(/^\d+\.\s|\-\s/, '')}</li>`;
      }
      return line ? `<p>${line}</p>` : '';
    })
    .join('')
    // Replace sequences of <li>...</li> with <ul>...</ul> wrapper
    .replace(/(<li>.*?<\/li>\s*)+/gs, '<ul>$&</ul>'); 

  contentDiv.innerHTML = formattedContent;
  
  const timeDiv = document.createElement('div');
  timeDiv.className = 'message-time';
  timeDiv.textContent = new Date().toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' });
  
  messageDiv.appendChild(contentDiv);
  messageDiv.appendChild(timeDiv);
  chatMessages.appendChild(messageDiv);
  
  // Scroll to bottom
  const chatContainer = document.querySelector('.chat-container');
  chatContainer.scrollTop = chatContainer.scrollHeight;
}

// Show typing indicator
function showTypingIndicator() {
  // Remove old loading if it exists
  const existingLoading = document.querySelector('.bot-loading');
  if (existingLoading) {
    existingLoading.remove();
  }
  
  const chatMessages = document.getElementById('chatMessages');
  const loadingMessage = document.createElement('div');
  loadingMessage.className = 'chat-message bot-message bot-loading';
  loadingMessage.id = 'typingIndicator';
  loadingMessage.innerHTML = '<div class="message-content"><p>BioMistral Assistant is thinking... (Please wait)</p></div><div class="message-time">...</div>';
  chatMessages.appendChild(loadingMessage);
  
  const chatContainer = document.querySelector('.chat-container');
  chatContainer.scrollTop = chatContainer.scrollHeight;
}

function hideTypingIndicator() {
  const indicator = document.getElementById('typingIndicator');
  if (indicator) {
    indicator.remove();
  }
}

// Handle quick actions (now calls the BioMistral quick_info API)
async function handleQuickAction(action) {
  switch(action) {
    case 'overview':
    case 'symptoms':
    case 'treatment':
    case 'prevention':
    case 'prognosis':
    case 'specialist':
    case 'support':
        // Use the topic directly in the URL for the quick_info endpoint
        await handleQuickInfoRequest(action);
        break;
      
    case 'hospitals':
      openModal('hospitalModal');
      break;
      
    case 'report':
      if (patientData) {
        // This function is now async and fetches the report from the backend
        await generateReportPreview(); 
        openModal('reportModal');
      } else {
        addChatMessage('Please complete the health assessment first to generate a report. Use the form on the left to enter your health parameters and click "Analyze Health Risk".', 'bot');
      }
      break;
      
    case 'question':
      document.getElementById('chatInput').focus();
      addChatMessage('I\'m here to answer your questions! Type your question below and I\'ll help you with information about diabetes, symptoms, treatment, prevention, or any other concerns you may have.', 'bot');
      break;
      
    case 'emergency':
      openModal('emergencyModal');
      break;
      
    case 'clear':
      if (confirm('Are you sure you want to clear the chat history? This will also clear the AI\'s memory.')) {
        await clearChat();
      }
      break;
  }
}

// New function to handle Quick Info requests
async function handleQuickInfoRequest(topic) {
    // Determine which patient data to send 
    const dataToSend = patientData && patientData.prediction !== undefined ? patientData : {
        ...currentInputs,
        prediction: currentInputs.glucose > 140 || currentInputs.bmi > 30 ? 1 : 0, 
        riskScore: calculatePrediction().riskScore
    };
    
    // Set a user message for context
    const userMessage = `Quick Info Request: Get detailed information on ${topic.charAt(0).toUpperCase() + topic.slice(1)} related to diabetes.`;
    addChatMessage(userMessage, 'user');
    
    showTypingIndicator();

    try {
        const response = await fetch(`${BACKEND_URL}/api/quick_info/${topic}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                patientData: dataToSend
            })
        });

        hideTypingIndicator();

        if (response.ok) {
            const data = await response.json();
            addChatMessage(data.response, 'bot');
        } else {
            const errorData = await response.json().catch(() => ({}));
            addChatMessage(`Error fetching quick info from BioMistral. Status: ${response.status}.`, 'bot');
            console.error('API Error:', errorData);
        }
    } catch (error) {
        hideTypingIndicator();
        addChatMessage('Connection Error: Could not reach the backend server for quick info. Please ensure `backend_server.py` is running.', 'bot');
        console.error('Fetch Error:', error);
    }
}


// Modal functions
function openModal(modalId) {
  document.getElementById(modalId).classList.add('active');
}

function closeModal(modalId) {
  document.getElementById(modalId).classList.remove('active');
}

// Generate report preview (now fetches personalized report from backend)
async function generateReportPreview() {
    if (!patientData || patientData.prediction === undefined) {
        addChatMessage("Please run the Diabetes Risk Assessment first before generating a personalized report.", 'bot');
        return;
    }
    
    const modalTitle = document.getElementById('reportModalTitle');
    const reportPreview = document.getElementById('reportPreview');
    const generateBtn = document.getElementById('downloadReportBtn');
    
    modalTitle.textContent = 'Generating Personalized Health Report...';
    reportPreview.textContent = 'Generating personalized report with BioMistral-7B... (This may take a few seconds)';
    generateBtn.disabled = true;

    // Use the full patientData which includes the 0/1 prediction key
    const dataToSend = patientData; 
    
    try {
        const response = await fetch(`${BACKEND_URL}/api/generate_report`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ 
                patientData: dataToSend
            })
        });

        generateBtn.disabled = false;
        
        if (response.ok) {
            const data = await response.json();
            modalTitle.textContent = 'Personalized Health Assessment Report';
            // Store the full report content in a data-attribute for downloadReport()
            reportPreview.dataset.fullReport = data.report; 
            reportPreview.textContent = data.report; // Display the full report text from the backend
        } else {
            const errorData = await response.json().catch(() => ({}));
            const errorMessage = `Error: Could not generate report. Check your backend server. \nServer response: ${errorData.error || response.statusText}`;
            reportPreview.textContent = errorMessage;
            reportPreview.dataset.fullReport = errorMessage; // Store error message for download
        }
    } catch (error) {
        generateBtn.disabled = false;
        const connectionError = `Connection Error: Could not reach the backend server. Please ensure it is running.`;
        reportPreview.textContent = connectionError;
        reportPreview.dataset.fullReport = connectionError;
    }
}

// Download report
function downloadReport() {
    // Get the report content from the data attribute set by generateReportPreview
    const reportText = document.getElementById('reportPreview').dataset.fullReport; 
    
    if (!reportText || reportText.startsWith("Error:") || reportText.startsWith("Connection Error:")) {
        addChatMessage('Cannot download report. Please ensure the backend server is running and the report was successfully generated.', 'bot');
        closeModal('reportModal');
        return;
    }

    const blob = new Blob([reportText], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `Diabetes_Risk_Assessment_${new Date().toISOString().split('T')[0]}.txt`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    
    addChatMessage('Your personalized health report has been downloaded successfully! Please share this report with your healthcare provider.', 'bot');
    closeModal('reportModal');
}

// Clear chat (now clears backend memory)
async function clearChat() {
  // 1. Clear backend memory and generate a new session ID
  try {
      await fetch(`${BACKEND_URL}/api/clear_conversation/${sessionId}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' }
      });
      // 2. Generate a new session ID for the next conversation
      sessionId = 'session-' + Date.now() + '-' + Math.random().toString(36).substring(2, 9);

  } catch (e) {
      console.error("Error clearing backend memory, proceeding with local clear:", e);
      addChatMessage("Warning: Could not connect to the backend server to clear the AI's memory. Local chat cleared.", 'bot');
      // Still generate a new session ID so new requests don't use the old ID
      sessionId = 'session-' + Date.now() + '-' + Math.random().toString(36).substring(2, 9);
  }
  
  // 3. Clear local history and UI
  chatHistory = [];
  const chatMessages = document.getElementById('chatMessages');
  chatMessages.innerHTML = `
    <div class="chat-message bot-message">
      <div class="message-content">
        <p>👋 Hello! I'm your BioMistral Assistant. My memory has been cleared, and I'm ready to start a new, private conversation.</p>
        <p>Click any button above or ask me anything about diabetes care, symptoms, treatment, or prevention.</p>
      </div>
      <div class="message-time">Just now</div>
    </div>
  `;
}

// Initialize on page load
window.addEventListener('DOMContentLoaded', init);