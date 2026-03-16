# """
# Mini AI Model Trainer Framework
# A Python OOP demonstration simulating a machine learning training framework.

# Demonstrates the following OOP concepts:
# - Class attributes vs instance attributes
# - Abstraction (ABC module)
# - Inheritance
# - Method overriding
# - super() usage
# - Polymorphism
# - Composition
# - Aggregation
# - Magic methods (__repr__)
# """

# from abc import ABC, abstractmethod


# # =============================================================================
# # ModelConfig Class - Configuration for models
# # =============================================================================
# class ModelConfig:
#     """
#     Configuration class for model parameters.
#     Demonstrates: Instance attributes, Magic methods (__repr__)
#     """

#     def __init__(self, model_name: str, learning_rate: float = 0.01, epochs: int = 10):
#         """
#         Initialize model configuration.

#         Args:
#             model_name: Name of the model
#             learning_rate: Learning rate for training (default: 0.01)
#             epochs: Number of training epochs (default: 10)
#         """
#         self.model_name = model_name        # Instance attribute
#         self.learning_rate = learning_rate  # Instance attribute with default
#         self.epochs = epochs                # Instance attribute with default

#     def __repr__(self):
#         """
#         Magic method for string representation.
#         Returns a formatted config string.
#         """
#         return f"[Config] {self.model_name} | lr={self.learning_rate} | epochs={self.epochs}"


# # =============================================================================
# # BaseModel - Abstract Base Class
# # =============================================================================
# class BaseModel(ABC):
#     """
#     Abstract base class for all ML models.
#     Demonstrates: Abstraction, Class attributes, Composition
#     """

#     model_count = 0  # Class attribute - shared across all instances

#     def __init__(self, config: ModelConfig):
#         """
#         Initialize the base model.

#         Args:
#             config: ModelConfig object (Composition - model HAS-A config)
#         """
#         self.config = config  # Composition: BaseModel contains ModelConfig
#         BaseModel.model_count += 1  # Increment class attribute on instance creation

#     @abstractmethod
#     def train(self, data):
#         """
#         Abstract method for training the model.
#         Must be implemented by all subclasses.
#         """
#         pass

#     @abstractmethod
#     def evaluate(self, data):
#         """
#         Abstract method for evaluating the model.
#         Must be implemented by all subclasses.
#         """
#         pass


# # =============================================================================
# # LinearRegressionModel - Concrete Model Implementation
# # =============================================================================
# class LinearRegressionModel(BaseModel):
#     """
#     Linear Regression model implementation.
#     Demonstrates: Inheritance, Method overriding, super()
#     """

#     def __init__(self, config: ModelConfig):
#         """
#         Initialize Linear Regression model.
#         Uses super() to call parent constructor.
#         """
#         super().__init__(config)  # Call parent class constructor
#         self.model_type = "Linear Regression"

#     def train(self, data):
#         """
#         Override train method for linear regression.
#         Simulates training process.
#         """
#         print(f"\n{'='*50}")
#         print(f"Training {self.model_type}...")
#         print(f"Using config: {self.config}")
#         print(f"Processing {len(data)} samples...")
#         # Simulated training logic
#         for epoch in range(self.config.epochs):
#             print(f"  Epoch {epoch + 1}/{self.config.epochs}: Computing gradients...")
#         print(f"{self.model_type} training complete!")

#     def evaluate(self, data):
#         """
#         Override evaluate method for linear regression.
#         Returns dummy MSE (Mean Squared Error) value.
#         """
#         print(f"\nEvaluating {self.model_type}...")
#         # Simulated evaluation - dummy MSE calculation
#         mse = 0.025  # Dummy Mean Squared Error value
#         print(f"Results: MSE = {mse:.4f}")
#         print(f"R² Score = 0.975")
#         return mse


# # =============================================================================
# # NeuralNetworkModel - Concrete Model Implementation
# # =============================================================================
# class NeuralNetworkModel(BaseModel):
#     """
#     Neural Network model implementation.
#     Demonstrates: Inheritance, Additional attributes, Polymorphism
#     """

#     def __init__(self, config: ModelConfig, layers: list):
#         """
#         Initialize Neural Network model.

#         Args:
#             config: ModelConfig object
#             layers: List of integers representing layer sizes
#         """
#         super().__init__(config)  # Call parent class constructor
#         self.model_type = "Neural Network"
#         self.layers = layers  # Additional attribute specific to NN
#         self.num_layers = len(layers)

#     def train(self, data):
#         """
#         Override train method for neural network.
#         Simulates forward/backward propagation training.
#         """
#         print(f"\n{'='*50}")
#         print(f"Training {self.model_type}...")
#         print(f"Using config: {self.config}")
#         print(f"Architecture: {self.layers}")
#         print(f"Processing {len(data)} samples...")
#         # Simulated training with forward/backward pass
#         for epoch in range(self.config.epochs):
#             print(f"  Epoch {epoch + 1}/{self.config.epochs}: Forward pass -> Backward pass -> Update weights")
#         print(f"{self.model_type} training complete!")

#     def evaluate(self, data):
#         """
#         Override evaluate method for neural network.
#         Returns dummy accuracy value.
#         """
#         print(f"\nEvaluating {self.model_type}...")
#         # Simulated evaluation - dummy accuracy
#         accuracy = 0.94  # Dummy accuracy value
#         print(f"Results: Accuracy = {accuracy:.2%}")
#         print(f"Loss = 0.18")
#         return accuracy


# # =============================================================================
# # DataLoader Class - Dataset Container
# # =============================================================================
# class DataLoader:
#     """
#     DataLoader class to hold dataset.
#     Demonstrates: Aggregation (Trainer uses DataLoader but doesn't own it)
#     """

#     def __init__(self, dataset: list):
#         """
#         Initialize DataLoader with dataset.

#         Args:
#             dataset: List of data samples
#         """
#         self.dataset = dataset  # Aggregation: DataLoader holds the data

#     def __len__(self):
#         """Magic method to return dataset length."""
#         return len(self.dataset)

#     def __repr__(self):
#         """Magic method for string representation."""
#         return f"DataLoader(samples={len(self.dataset)}, data={self.dataset})"


# # =============================================================================
# # Trainer Class - Training Orchestrator
# # =============================================================================
# class Trainer:
#     """
#     Trainer class that orchestrates model training.
#     Demonstrates: Polymorphism, Aggregation, Composition
#     """

#     def __init__(self, model: BaseModel, dataloader: DataLoader):
#         """
#         Initialize Trainer.

#         Args:
#             model: Any BaseModel subclass (Polymorphism)
#             dataloader: DataLoader object (Aggregation)
#         """
#         self.model = model        # Composition: Trainer HAS-A model
#         self.dataloader = dataloader  # Aggregation: Trainer uses DataLoader

#     def run(self):
#         """
#         Execute the training pipeline.
#         Demonstrates: Polymorphism - works with any BaseModel subclass
#         """
#         print(f"\n{'#'*50}")
#         print(f"# Trainer Starting")
#         print(f"# Model: {self.model.model_type}")
#         print(f"{'#'*50}")

#         # Polymorphism: calls appropriate train() based on actual model type
#         self.model.train(self.dataloader.dataset)

#         # Polymorphism: calls appropriate evaluate() based on actual model type
#         self.model.evaluate(self.dataloader.dataset)

#         print(f"\n{'#'*50}")
#         print(f"# Trainer Complete")
#         print(f"{'#'*50}")


# # =============================================================================
# # Main Function - Program Entry Point
# # =============================================================================
# def main():
#     """
#     Main function demonstrating the complete framework usage.
#     Shows all OOP concepts working together.
#     """
#     print("=" * 60)
#     print("MINI AI MODEL TRAINER FRAMEWORK")
#     print("Demonstrating Python OOP Concepts")
#     print("=" * 60)

#     # Step 1: Create configurations for different models
#     print("\n[Step 1] Creating Model Configurations...")
#     linear_config = ModelConfig("LinearRegression", learning_rate=0.01, epochs=5)
#     neural_config = ModelConfig("NeuralNetwork", learning_rate=0.001, epochs=10)

#     # Demonstrate __repr__ magic method
#     print(linear_config)
#     print(neural_config)

#     # Step 2: Create model instances (demonstrates inheritance, super())
#     print("\n[Step 2] Creating Model Instances...")
#     linear_model = LinearRegressionModel(linear_config)
#     neural_model = NeuralNetworkModel(neural_config, layers=[64, 32, 16, 1])

#     # Demonstrate class attribute (shared across all BaseModel instances)
#     print(f"\nTotal models created: {BaseModel.model_count}")

#     # Step 3: Create dataset and DataLoader
#     print("\n[Step 3] Creating Dataset and DataLoader...")
#     dataset = [1, 2, 3, 4, 5]  # Sample training data
#     dataloader = DataLoader(dataset)
#     print(f"Dataset: {dataset}")
#     print(f"DataLoader: {dataloader}")

#     # Step 4: Create trainers and run training (demonstrates polymorphism)
#     print("\n[Step 4] Running Trainers...")

#     # Trainer for Linear Regression
#     trainer1 = Trainer(linear_model, dataloader)
#     trainer1.run()

#     # Trainer for Neural Network
#     trainer2 = Trainer(neural_model, dataloader)
#     trainer2.run()

#     # Final Summary
#     print("\n" + "=" * 60)
#     print("EXECUTION COMPLETE")
#     print("=" * 60)
#     print(f"\nOOP Concepts Demonstrated:")
#     print("  [OK] Class attributes (BaseModel.model_count)")
#     print("  [OK] Instance attributes (config, layers, dataset)")
#     print("  [OK] Abstraction (BaseModel as ABC with abstract methods)")
#     print("  [OK] Inheritance (LinearRegressionModel, NeuralNetworkModel)")
#     print("  [OK] Method overriding (train(), evaluate())")
#     print("  [OK] super() (calling parent constructor)")
#     print("  [OK] Polymorphism (Trainer works with any BaseModel)")
#     print("  [OK] Composition (Model has Config, Trainer has Model)")
#     print("  [OK] Aggregation (Trainer uses DataLoader)")
#     print("  [OK] Magic methods (__repr__, __len__)")
#     print(f"\nTotal models in framework: {BaseModel.model_count}")
#     print("=" * 60)


# # Entry point guard
# if __name__ == "__main__":
#     main()
