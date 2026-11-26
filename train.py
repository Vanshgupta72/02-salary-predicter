"""Train and evaluate the salary prediction model."""
from src.modeling import train_model

if __name__ == "__main__":
    model, metrics = train_model()
    print("Training completed.")
    for key, value in metrics.items():
        print(f"{key}: {value}")
