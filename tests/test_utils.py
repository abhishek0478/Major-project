from src.utils import save_object, load_object

sample_data = {
    "name": "Customer Purchase Prediction",
    "accuracy": 0.72
}

save_object("artifacts/test_object.pkl", sample_data)

loaded_data = load_object("artifacts/test_object.pkl")

print("Loaded object:", loaded_data)
print("Utils test completed successfully!")