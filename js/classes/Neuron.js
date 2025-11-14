class Neuron {
    constructor(numInputs) {
        this.weights = [];
        for (let i = 0; i < numInputs; i++) {
            this.weights.push(Math.random() * 2 - 1); // Initialize weights randomly between -1 and 1
        }
        this.bias = Math.random() * 2 - 1;
    }

    // Sigmoid activation function
    activate(sum) {
        return 1 / (1 + Math.exp(-sum));
    }

    // Derivative of the sigmoid function, used in backpropagation
    derivative(output) {
        return output * (1 - output);
    }

    feedForward(inputs) {
        let sum = this.bias;
        for (let i = 0; i < this.weights.length; i++) {
            sum += inputs[i] * this.weights[i];
        }
        this.output = this.activate(sum);
        return this.output;
    }
}

export default Neuron;