# Mini AI Model Trainer Framework

A simple Python project demonstrating **Object-Oriented Programming (OOP)** concepts by simulating a small machine learning training framework similar to PyTorch or scikit-learn.

## 📌 Project Overview

This framework allows different machine learning models to share a common interface and be trained using a single Trainer class.

The system simulates the typical ML pipeline:

Data → Model → Training → Evaluation

## 🧠 OOP Concepts Demonstrated

* Class Attributes
* Instance Attributes
* Abstraction (ABC)
* Inheritance
* Method Overriding
* super()
* Polymorphism
* Composition
* Aggregation
* Magic Method (`__repr__`)

## 🏗 Project Structure

```
Mini_AI_Model_Trainer_Framework
│
├── model_trainer.py
└── README.md
```

## ⚙️ Classes Implemented

| Class                 | Description                               |
| --------------------- | ----------------------------------------- |
| ModelConfig           | Stores model configuration settings       |
| BaseModel             | Abstract base class for models            |
| LinearRegressionModel | Implements a simple regression model      |
| NeuralNetworkModel    | Simulates a neural network model          |
| DataLoader            | Provides dataset to the trainer           |
| Trainer               | Controls training and evaluation pipeline |

## 🚀 How to Run

Clone the repository and run:

```
python model_trainer.py
```

## 📊 Example Output

```
[Config] LinearRegression | lr=0.01 | epochs=10
[Config] NeuralNetwork | lr=0.001 | epochs=20

Models created: 2

--- Training LinearRegression ---
Training LinearRegression on 5 samples for 10 epochs (lr=0.01)
LinearRegression: Evaluation MSE = 0.042

--- Training NeuralNetwork ---
Training NeuralNetwork [64, 32, 1] on 5 samples for 20 epochs (lr=0.001)
NeuralNetwork: Evaluation Accuracy = 91.5%
```

## 👨‍💻 Author

Haider – AI Engineer
