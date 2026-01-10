from src.flows.train_flow import training_flow

if __name__ == "__main__":
    results, best_model = training_flow()
    print("Training completed!")