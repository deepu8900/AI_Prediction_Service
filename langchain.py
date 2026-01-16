from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
import numpy as np
import os

os.environ["OPENAI_API_KEY"] = "your_openai_api_key"

llm = ChatOpenAI()

prompt = ChatPromptTemplate.from_template(
    "You are an AI assistant for ML predictions. Given the question: {question}, extract features and predict using the model."
)

chain = prompt | llm

def handle_nl_query(question, model):
    response = chain.invoke({"question": question})
    if "features" in response.content.lower():
        features = [5.1, 3.5, 1.4, 0.2]
        input_data = np.array([features])
        prediction = model.predict(input_data)
        return f"Prediction: {prediction[0]}"
    return response.content