class Network {
    constructor(inputNodes, hiddenNodes, outputNodes) {
        this.inputNodes = inputNodes;
        this.hiddenNodes = hiddenNodes;
        this.outputNodes = outputNodes;

        // Initialize layers
        this.hiddenLayer = [];
        for (let i = 0; i < hiddenNodes; i++) {
            this.hiddenLayer.push(new Neuron(inputNodes));
        }

        this.outputLayer = [];
        for (let i = 0; i < outputNodes; i++) {
            this.outputLayer.push(new Neuron(hiddenNodes));
        }
    }

    // Propagate data forward
    feedForward(inputArray) {
        let hiddenOutputs = this.hiddenLayer.map(neuron => neuron.feedForward(inputArray));
        let outputOutputs = this.outputLayer.map(neuron => neuron.feedForward(hiddenOutputs));
        return outputOutputs;
    }

    // Train the network using backpropagation
    backpropagate(inputArray, targetArray) {
        // 1. Forward pass to get outputs
        this.feedForward(inputArray);
        
        // 2. Calculate output layer errors and deltas
        const outputDeltas = this.outputLayer.map((neuron, i) => {
            const error = targetArray[i] - neuron.output;
            return error * neuron.derivative(neuron.output);
        });

        // 3. Calculate hidden layer errors and deltas
        const hiddenDeltas = this.hiddenLayer.map((neuron, i) => {
            let error = 0;
            for (let j = 0; j < this.outputLayer.length; j++) {
                error += this.outputLayer[j].weights[i] * outputDeltas[j];
            }
            return error * neuron.derivative(neuron.output);
        });

        // 4. Update output layer weights and biases
        this.outputLayer.forEach((neuron, i) => {
            for (let j = 0; j < neuron.weights.length; j++) {
                neuron.weights[j] += LEARNING_RATE * outputDeltas[i] * this.hiddenLayer[j].output;
            }
            neuron.bias += LEARNING_RATE * outputDeltas[i];
        });

        // 5. Update hidden layer weights and biases
        this.hiddenLayer.forEach((neuron, i) => {
            for (let j = 0; j < neuron.weights.length; j++) {
                neuron.weights[j] += LEARNING_RATE * hiddenDeltas[i] * inputArray[j];
            }
            neuron.bias += LEARNING_RATE * hiddenDeltas[i];
        });
    }
}

export default Network;