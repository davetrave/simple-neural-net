// File: /neural-network-playground/neural-network-playground/js/main.js

document.addEventListener('DOMContentLoaded', () => {
    // Display a message box to the user
    function showMessage(message, duration = 3000) {
        const existingOverlay = document.querySelector('.message-box-overlay');
        if (existingOverlay) existingOverlay.remove();
        
        const overlay = document.createElement('div');
        overlay.className = 'message-box-overlay';
        document.body.appendChild(overlay);

        const messageBox = document.createElement('div');
        messageBox.className = 'message-box';
        messageBox.innerHTML = `
            <p class="text-lg font-medium">${message}</p>
            <button class="mt-4 px-4 py-2 bg-gray-200 rounded-lg text-gray-700 hover:bg-gray-300">OK</button>
        `;
        document.body.appendChild(messageBox);

        const closeButton = messageBox.querySelector('button');
        closeButton.onclick = () => {
            messageBox.remove();
            overlay.remove();
        };

        setTimeout(() => {
            if (messageBox) messageBox.remove();
            if (overlay) overlay.remove();
        }, duration);
    }

    const canvas = document.getElementById('neuralNetworkCanvas');
    const ctx = canvas.getContext('2d');
    const trainBtn = document.getElementById('trainBtn');
    const resetBtn = document.getElementById('resetBtn');
    const predictBtn = document.getElementById('predictBtn');
    const epochsEl = document.getElementById('epochs');
    const lossEl = document.getElementById('loss');

    const LEARNING_RATE = 0.1;
    const EPOCHS = 5000;

    // Simple data for the XOR problem
    const trainingData = [
        { input: [0, 0], output: [0] },
        { input: [0, 1], output: [1] },
        { input: [1, 0], output: [1] },
        { input: [1, 1], output: [0] }
    ];

    let network;
    let currentEpoch = 0;
    let trainingInterval;

    function initNetwork() {
        network = new Network(2, 4, 1); // 2 inputs, 4 hidden neurons, 1 output
    }

    function train() {
        if (trainingInterval) return; // Prevent multiple training sessions

        showMessage("Training network...", 5000);

        trainingInterval = setInterval(() => {
            if (currentEpoch >= EPOCHS) {
                clearInterval(trainingInterval);
                trainingInterval = null;
                showMessage("Training complete!");
                return;
            }

            // Shuffle training data to prevent the network from getting stuck
            trainingData.sort(() => Math.random() - 0.5);

            let totalLoss = 0;
            trainingData.forEach(item => {
                network.backpropagate(item.input, item.output);
                const prediction = network.feedForward(item.input);
                totalLoss += Math.pow(item.output[0] - prediction[0], 2);
            });

            currentEpoch++;
            epochsEl.textContent = currentEpoch;
            lossEl.textContent = (totalLoss / trainingData.length).toFixed(4);

            drawCanvas();
        }, 10);
    }

    function reset() {
        clearInterval(trainingInterval);
        trainingInterval = null;
        initNetwork();
        currentEpoch = 0;
        epochsEl.textContent = 0;
        lossEl.textContent = 'Calculating...';
        drawCanvas();
        showMessage("Network reset!");
    }

    function predict(x, y) {
        const scaledX = x / canvas.width;
        const scaledY = y / canvas.height;
        const prediction = network.feedForward([scaledX, scaledY])[0];
        return prediction;
    }

    function drawCanvas() {
        ctx.clearRect(0, 0, canvas.width, canvas.height);

        // Draw decision boundary
        const gridSize = 10;
        for (let x = 0; x < canvas.width; x += gridSize) {
            for (let y = 0; y < canvas.height; y += gridSize) {
                const pred = predict(x, y);
                const colorValue = Math.floor(pred * 255);
                ctx.fillStyle = `rgb(${colorValue}, 0, ${255 - colorValue})`;
                ctx.fillRect(x, y, gridSize, gridSize);
            }
        }

        // Draw training data points
        trainingData.forEach(item => {
            const x = item.input[0] * canvas.width;
            const y = item.input[1] * canvas.height;
            const color = item.output[0] === 1 ? '#059669' : '#DC2626';
            drawPoint(x, y, 10, color);
        });
    }

    function drawPoint(x, y, size, color) {
        ctx.beginPath();
        ctx.arc(x, y, size, 0, 2 * Math.PI);
        ctx.fillStyle = color;
        ctx.fill();
        ctx.strokeStyle = '#fff';
        ctx.lineWidth = 2;
        ctx.stroke();
    }

    canvas.addEventListener('click', (e) => {
        if (trainingInterval) {
            showMessage("Training in progress. Please wait or press Reset.");
            return;
        }
        const rect = canvas.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;

        const prediction = predict(x, y);
        const color = prediction > 0.5 ? 'green' : 'red';
        const message = `Prediction for (${x.toFixed(0)}, ${y.toFixed(0)}): ${prediction.toFixed(4)}. This is a ${color} point.`;
        showMessage(message);

        drawPoint(x, y, 10, color);
    });

    trainBtn.addEventListener('click', train);
    resetBtn.addEventListener('click', reset);
    predictBtn.addEventListener('click', () => {
        if (trainingInterval) {
            showMessage("Training in progress. Please wait or press Reset.");
            return;
        }
        showMessage("Click on the canvas to see a prediction.");
    });

    // Initial setup
    initNetwork();
    drawCanvas();
});