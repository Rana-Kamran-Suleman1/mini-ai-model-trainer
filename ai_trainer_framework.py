"""
Mini AI Model Trainer Framework

Demonstrates core OOP concepts:
- Attributes (class & instance)
- Inheritance
- Composition
- Aggregation
- Methods
- Polymorphism
- super()
- Abstraction (ABC)
"""

from abc import ABC, abstractmethod


# =============================================================================
# ModelConfig - Stores model settings (Composition object)
# =============================================================================
class ModelConfig:
    """Stores model configuration settings. Used via composition in models."""

    def __init__(self, model_name: str, learning_rate: float = 0.01, epochs: int = 10):
        self.model_name = model_name
        self.learning_rate = learning_rate
        self.epochs = epochs

    def __repr__(self):
        return f"[Config] {self.model_name} | lr={self.learning_rate} | epochs={self.epochs}"


# =============================================================================
# BaseModel - Abstract Base Class (Abstraction)
# =============================================================================
class BaseModel(ABC):
    """
    Abstract base class for all models.
    Demonstrates: Abstraction, Class Attribute, Composition
    """

    model_count = 0  # Class attribute

    def __init__(self, config: ModelConfig):
        self.config = config  # Composition: BaseModel "owns" a ModelConfig
        BaseModel.model_count += 1

    @abstractmethod
    def train(self, data):
        """Train the model on provided data."""
        pass

    @abstractmethod
    def evaluate(self, data):
        """Evaluate the model on provided data."""
        pass

    def __repr__(self):
        return f"{self.config.model_name}"


# =============================================================================
# LinearRegressionModel - Concrete model (Single Inheritance)
# =============================================================================
class LinearRegressionModel(BaseModel):
    """
    Linear Regression model implementation.
    Demonstrates: Single Inheritance, Method Overriding, super()
    """

    def __init__(self, config: ModelConfig):
        super().__init__(config)  # Calling parent __init__
        self.coefficients = None

    def train(self, data):
        """Override train() for linear regression."""
        n_samples = len(data) if isinstance(data, list) else data.shape[0]
        print(f"LinearRegression: Training on {n_samples} samples for {self.config.epochs} epochs (lr={self.config.learning_rate})")
        # Simulated training
        self.coefficients = [0.5] * n_samples
        return self

    def evaluate(self, data):
        """Override evaluate() for linear regression."""
        # Simulated evaluation - returns MSE
        mse = 0.042
        print(f"LinearRegression: Evaluation MSE = {mse:.3f}")
        return mse


# =============================================================================
# NeuralNetworkModel - Concrete model with extra attribute (Single Inheritance)
# =============================================================================
class NeuralNetworkModel(BaseModel):
    """
    Neural Network model implementation.
    Demonstrates: Single Inheritance, Method Overriding, super(), Instance Attribute
    """

    def __init__(self, config: ModelConfig, layers: list):
        super().__init__(config)  # Calling parent __init__
        self.layers = layers  # Extra instance attribute: list of layer sizes

    def train(self, data):
        """Override train() for neural network."""
        n_samples = len(data) if isinstance(data, list) else data.shape[0]
        layer_str = f"[{', '.join(map(str, self.layers))}]"
        print(f"NeuralNetwork {layer_str}: Training on {n_samples} samples for {self.config.epochs} epochs (lr={self.config.learning_rate})")
        # Simulated training
        return self

    def evaluate(self, data):
        """Override evaluate() for neural network."""
        # Simulated evaluation - returns accuracy
        accuracy = 91.5
        print(f"NeuralNetwork: Evaluation Accuracy = {accuracy:.1f}%")
        return accuracy


# =============================================================================
# DataLoader - Independent class (Aggregation)
# =============================================================================
class DataLoader:
    """
    Holds a dataset. Passed into Trainer as aggregation.
    Demonstrates: Aggregation (Trainer uses DataLoader but doesn't own it)
    """

    def __init__(self, data, labels=None):
        self.data = data
        self.labels = labels

    def __len__(self):
        return len(self.data) if isinstance(self.data, list) else self.data.shape[0]

    def __repr__(self):
        n_samples = len(self)
        return f"DataLoader(samples={n_samples})"


# =============================================================================
# Trainer - Orchestrates training pipeline (Polymorphism)
# =============================================================================
class Trainer:
    """
    Accepts any BaseModel + DataLoader.
    Demonstrates: Polymorphism, Aggregation
    """

    def __init__(self, model: BaseModel, data_loader: DataLoader):
        self.model = model  # Polymorphism: accepts any BaseModel subclass
        self.data_loader = data_loader  # Aggregation: external dependency

    def run(self):
        """
        Run the full training pipeline.
        Demonstrates polymorphism - works with any BaseModel.
        """
        print(f"--- Training {self.model.config.model_name} ---")
        self.model.train(self.data_loader.data)
        self.model.evaluate(self.data_loader.data)
        print()


# =============================================================================
# Main - Demonstration
# =============================================================================
def main():
    """Demonstrate the Mini AI Model Trainer Framework."""

    # Create configurations
    lr_config = ModelConfig("LinearRegression", learning_rate=0.01, epochs=10)
    nn_config = ModelConfig("NeuralNetwork", learning_rate=0.001, epochs=20)

    # Print configs (demonstrates __repr__)
    print(lr_config)
    print(nn_config)

    # Create models (demonstrates inheritance, composition, super())
    lr_model = LinearRegressionModel(lr_config)
    nn_model = NeuralNetworkModel(nn_config, layers=[64, 32, 1])

    print(f"Models created: {BaseModel.model_count}")
    print()

    # Create shared data loader (demonstrates aggregation)
    sample_data = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]]
    data_loader = DataLoader(sample_data)

    # Train models using Trainer (demonstrates polymorphism)
    trainer_lr = Trainer(lr_model, data_loader)
    trainer_lr.run()

    trainer_nn = Trainer(nn_model, data_loader)
    trainer_nn.run()


if __name__ == "__main__":
    main()
