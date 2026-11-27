# Save the model
model.save("my_model.pkl")
# Load the model
from darts.models import Model
model = Model.load("my_model.pkl")