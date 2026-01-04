import streamlit as st
import joblib
import numpy as np

# Load the trained model
model_filename = 'random_forest_iris_model.joblib'
model = joblib.load(model_filename)

# Define species names
species_names = ['setosa', 'versicolor', 'virginica']

# Streamlit app title
st.title('Iris Species Prediction App')

st.markdown("Enter the measurements of the Iris flower to predict its species.")

# Create input fields for features
sepal_length = st.slider('Sepal Length (cm)', min_value=4.0, max_value=8.0, value=5.4, step=0.1)
sepal_width = st.slider('Sepal Width (cm)', min_value=2.0, max_value=4.5, value=3.4, step=0.1)
petal_length = st.slider('Petal Length (cm)', min_value=1.0, max_value=7.0, value=1.3, step=0.1)
petal_width = st.slider('Petal Width (cm)', min_value=0.1, max_value=2.5, value=0.2, step=0.1)

# Predict button
if st.button('Predict Species'):
    # Create a NumPy array from the user's input
    input_features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

    # Make prediction
    prediction = model.predict(input_features)
    predicted_species_index = prediction[0]
    predicted_species_name = species_names[predicted_species_index]

    st.success(f'The predicted Iris species is: **{predicted_species_name}**')

# Display the code for app.py to the user, for example purposes
print("Save the above code as `app.py` and run `streamlit run app.py` in your terminal.")

# This code won't be saved as app.py automatically, but the user should manually save it.
# To facilitate the next step, we'll indicate this task as complete. This specific code cell
# is just for display within the notebook, not to create a file directly.
