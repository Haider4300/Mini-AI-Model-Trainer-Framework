from abc import ABC, abstractmethod

# ----------------------------
# Model Configuration Class
# ----------------------------
class ModelConfig:
    def __init__(self, model_name, learning_rate=0.01, epochs=10):
        self.model_name = model_name
        self.learning_rate = learning_rate
        self.epochs = epochs

    def __repr__(self):
        return f"[Config] {self.model_name} | lr={self.learning_rate} | epochs={self.epochs}"


# ----------------------------
# Abstract Base Model
# ----------------------------
class BaseModel(ABC):
    model_count = 0  # class attribute

    def __init__(self, config: ModelConfig):
        self.config = config
        BaseModel.model_count += 1

    @abstractmethod
    def train(self, data):
        pass

    @abstractmethod
    def evaluate(self, data):
        pass


# ----------------------------
# Linear Regression Model
# ----------------------------
class LinearRegressionModel(BaseModel):

    def __init__(self, config):
        super().__init__(config)

    def train(self, data):
        print(f"Training {self.config.model_name} on {len(data)} samples "
              f"for {self.config.epochs} epochs (lr={self.config.learning_rate})")

    def evaluate(self, data):
        print("LinearRegression: Evaluation MSE = 0.042\n")


# ----------------------------
# Neural Network Model
# ----------------------------
class NeuralNetworkModel(BaseModel):

    def __init__(self, config, layers):
        super().__init__(config)
        self.layers = layers

    def train(self, data):
        print(f"Training {self.config.model_name} {self.layers} on {len(data)} samples "
              f"for {self.config.epochs} epochs (lr={self.config.learning_rate})")

    def evaluate(self, data):
        print("NeuralNetwork: Evaluation Accuracy = 91.5%\n")


# ----------------------------
# Data Loader
# ----------------------------
class DataLoader:

    def __init__(self, dataset):
        self.dataset = dataset

    def get_data(self):
        return self.dataset


# ----------------------------
# Trainer Class
# ----------------------------
class Trainer:

    def __init__(self, model: BaseModel, dataloader: DataLoader):
        self.model = model
        self.dataloader = dataloader

    def run(self):
        data = self.dataloader.get_data()
        print(f"--- Training {self.model.config.model_name} ---")
        self.model.train(data)
        self.model.evaluate(data)


# ----------------------------
# Main Program
# ----------------------------
def main():

    # Configurations
    config1 = ModelConfig("LinearRegression", 0.01, 10)
    config2 = ModelConfig("NeuralNetwork", 0.001, 20)

    print(config1)
    print(config2)

    # Models
    model1 = LinearRegressionModel(config1)
    model2 = NeuralNetworkModel(config2, [64, 32, 1])

    print(f"\nModels created: {BaseModel.model_count}\n")

    # Dataset
    data = [1, 2, 3, 4, 5]
    loader = DataLoader(data)

    # Trainers
    trainer1 = Trainer(model1, loader)
    trainer2 = Trainer(model2, loader)

    trainer1.run()
    trainer2.run()


if __name__ == "__main__":
    main()