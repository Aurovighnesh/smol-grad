let pyodide = null;
let lossChart = null;
let isTraining = false;

// Initialize Pyodide
async function initPyodide() {
    const statusEl = document.getElementById('status');
    statusEl.textContent = 'Loading Pyodide (this may take a moment)...';
    statusEl.className = 'status training';
    
    try {
        console.log('Loading Pyodide...');
        pyodide = await loadPyodide();
        console.log('Pyodide loaded successfully');
        
        statusEl.textContent = 'Loading engine.py...';
        
        // Load the engine.py file
        const response = await fetch('engine.py');
        if (!response.ok) {
            throw new Error(`Failed to load engine.py: ${response.status} ${response.statusText}`);
        }
        const engineCode = await response.text();
        console.log('Engine code loaded, executing...');
        
        // Run the engine code to define classes
        pyodide.runPython(engineCode);
        console.log('Engine code executed successfully');
        
        statusEl.textContent = 'Ready to train!';
        statusEl.className = 'status complete';
    } catch (error) {
        const errorMsg = `Error: ${error.message}`;
        statusEl.textContent = errorMsg;
        statusEl.className = 'status error';
        console.error('Pyodide initialization error:', error);
        alert(`Failed to initialize: ${error.message}\n\nCheck the browser console for details.`);
    }
}

// Initialize Chart.js
function initChart() {
    try {
        const ctx = document.getElementById('loss-chart').getContext('2d');
        lossChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'Loss',
                data: [],
                borderColor: 'rgb(102, 126, 234)',
                backgroundColor: 'rgba(102, 126, 234, 0.1)',
                tension: 0.4,
                fill: true
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    display: true
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    title: {
                        display: true,
                        text: 'Loss'
                    }
                },
                x: {
                    title: {
                        display: true,
                        text: 'Epoch'
                    }
                }
            }
        }
    });
    } catch (error) {
        console.error('Chart initialization error:', error);
        document.getElementById('loss-chart').parentElement.innerHTML = 
            '<div class="status error">Chart.js failed to load. Please refresh the page.</div>';
    }
}

// Generate sample training data (reduced to 6 samples for faster training)
function generateTrainingData(inputSize) {
    const xTrain = [];
    const yTrain = [];
    
    // Generate 6 samples (reduced from 8 for faster training)
    for (let i = 0; i < 6; i++) {
        const sample = [];
        for (let j = 0; j < inputSize; j++) {
            sample.push((Math.random() * 4 - 2).toFixed(1)); // Random values between -2 and 2
        }
        xTrain.push(sample);
        yTrain.push(Math.random() > 0.5 ? 1.0 : -1.0); // Random labels
    }
    
    return { xTrain, yTrain };
}

// Train the network with real-time progress
async function trainNetwork() {
    if (isTraining || !pyodide) {
        return;
    }
    
    isTraining = true;
    const trainBtn = document.getElementById('train-btn');
    const statusEl = document.getElementById('status');
    const predictionsEl = document.getElementById('predictions-content');
    const quickMode = document.getElementById('quick-mode').checked;
    
    trainBtn.disabled = true;
    statusEl.textContent = 'Initializing training...';
    statusEl.className = 'status training';
    predictionsEl.textContent = '';
    
    // Get configuration
    const inputSize = parseInt(document.getElementById('input-size').value);
    const hiddenLayersStr = document.getElementById('hidden-layers').value;
    const hiddenLayers = hiddenLayersStr.split(',').map(s => parseInt(s.trim()));
    const learningRate = parseFloat(document.getElementById('learning-rate').value);
    const epochs = parseInt(document.getElementById('epochs').value);
    
    // Generate training data
    const { xTrain, yTrain } = generateTrainingData(inputSize);
    
    // Initialize chart
    lossChart.data.labels = [];
    lossChart.data.datasets[0].data = [];
    lossChart.update();
    
    // Show progress bar
    const progressContainer = document.getElementById('progress-container');
    const progressBar = document.getElementById('progress-bar');
    const progressText = document.getElementById('progress-text');
    const epochText = document.getElementById('epoch-text');
    progressContainer.style.display = 'block';
    progressBar.style.width = '0%';
    
    try {
        const startTime = performance.now();
        const chunkSize = quickMode ? 10 : 5; // Epochs per chunk
        
        // Initialize network and data in Python
        const initCode = `
import json

# Create network
n = MLP(${inputSize}, ${JSON.stringify(hiddenLayers)})

# Training data - pre-convert to Value objects once
x_train = ${JSON.stringify(xTrain)}
y_train = ${JSON.stringify(yTrain)}
x_train_values = [[Value(float(xi)) for xi in x] for x in x_train]
y_train_values = [Value(float(yt)) for yt in y_train]

# Store in global scope for chunked training
globals()['n'] = n
globals()['x_train_values'] = x_train_values
globals()['y_train_values'] = y_train_values
globals()['loss_history'] = []
globals()['learning_rate'] = ${learningRate}
`;
        
        pyodide.runPython(initCode);
        
        // Train in chunks with real-time updates
        for (let startEpoch = 0; startEpoch < epochs; startEpoch += chunkSize) {
            const endEpoch = Math.min(startEpoch + chunkSize, epochs);
            const currentChunk = endEpoch - startEpoch;
            
            // Update progress bar and status
            const progress = (endEpoch / epochs) * 100;
            progressBar.style.width = `${progress}%`;
            progressText.textContent = `${progress.toFixed(1)}%`;
            epochText.textContent = `Epoch ${endEpoch}/${epochs}`;
            statusEl.textContent = `Training... Epoch ${endEpoch}/${epochs} (${progress.toFixed(1)}%)`;
            
            // Run training chunk
            const chunkCode = `
# Train ${currentChunk} epochs
for i in range(${startEpoch}, ${endEpoch}):
    # Forward pass
    ypred = [n(x) for x in x_train_values]
    
    # Compute loss
    loss = sum((yout - yt)**2 for yt, yout in zip(y_train_values, ypred))
    loss_history.append(loss._data)
    
    # Zero gradients
    for p in n.params():
        p._grad = 0.0
    
    # Backward pass
    loss.backward()
    
    # Update parameters
    lr = learning_rate
    for p in n.params():
        p._data -= lr * p._grad

# Return current loss history
json.dumps(loss_history)
`;
            
            const resultStr = pyodide.runPython(chunkCode);
            const lossHistory = JSON.parse(resultStr);
            
            // Update chart in real-time
            lossChart.data.labels = lossHistory.map((_, i) => i);
            lossChart.data.datasets[0].data = lossHistory;
            lossChart.update('none'); // 'none' mode for smoother animation
            
            // Update status with current loss
            const currentLoss = lossHistory[lossHistory.length - 1];
            statusEl.textContent = `Training... Epoch ${endEpoch}/${epochs} (${progress}%) | Loss: ${currentLoss.toFixed(4)}`;
            
            // Allow UI to update
            await new Promise(resolve => setTimeout(resolve, 10));
        }
        
        // Get final predictions
        const predictionsCode = `
y_prd = [n(x) for x in x_train_values]
predictions = [y._data for y in y_prd]
json.dumps({
    'predictions': predictions,
    'final_loss': loss_history[-1] if loss_history else 0
})
`;
        
        const finalResultStr = pyodide.runPython(predictionsCode);
        const finalData = JSON.parse(finalResultStr);
        const elapsed = ((performance.now() - startTime) / 1000).toFixed(2);
        
        // Display predictions
        let predictionsHtml = '<div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px;">';
        finalData.predictions.forEach((pred, idx) => {
            predictionsHtml += `
                <div style="padding: 8px; background: white; border-radius: 5px;">
                    <strong>Sample ${idx + 1}:</strong> ${pred.toFixed(4)}<br>
                    <small>Target: ${yTrain[idx]}</small>
                </div>
            `;
        });
        predictionsHtml += '</div>';
        predictionsEl.innerHTML = predictionsHtml;
        
        // Complete progress bar
        progressBar.style.width = '100%';
        progressText.textContent = '100%';
        epochText.textContent = `Epoch ${epochs}/${epochs}`;
        
        statusEl.textContent = `Training complete! Final loss: ${finalData.final_loss.toFixed(4)} (${elapsed}s)`;
        statusEl.className = 'status complete';
        
    } catch (error) {
        statusEl.textContent = `Error: ${error.message}`;
        statusEl.className = 'status error';
        console.error(error);
    } finally {
        isTraining = false;
        trainBtn.disabled = false;
    }
}

// Reset function
function reset() {
    if (lossChart) {
        lossChart.data.labels = [];
        lossChart.data.datasets[0].data = [];
        lossChart.update();
    }
    document.getElementById('predictions-content').textContent = '';
    document.getElementById('status').textContent = 'Ready to train...';
    document.getElementById('status').className = 'status';
    document.getElementById('progress-container').style.display = 'none';
    document.getElementById('progress-bar').style.width = '0%';
}

// Event listeners
document.addEventListener('DOMContentLoaded', async () => {
    initChart();
    await initPyodide();
    
    document.getElementById('train-btn').addEventListener('click', trainNetwork);
    document.getElementById('reset-btn').addEventListener('click', reset);
});

