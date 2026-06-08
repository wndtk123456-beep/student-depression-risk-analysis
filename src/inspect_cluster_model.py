import pickle

with open("student_model.pkl", "rb") as f:
    data = pickle.load(f)

print(data)

