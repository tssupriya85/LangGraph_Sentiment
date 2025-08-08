LLM-Powered Review Analysis Agent
This project is a Streamlit application that uses a LangGraph agent to perform sentiment analysis and issue diagnosis on customer reviews. The agent is designed to intelligently route a review through a decision-making process, providing different outputs for positive and negative feedback.

✨ Features
Sentiment Analysis: Automatically determines if a review is positive or negative.

Structured Diagnosis: For negative reviews, an LLM diagnoses the issue by classifying its type, tone, and urgency.

Contextual Responses: Generates a warm, appreciative response for positive reviews and an empathetic, problem-focused response for negative ones.

Interactive UI: A user-friendly interface built with Streamlit for easy testing and demonstration.

⚙️ Prerequisites
Before you begin, ensure you have the following installed:

Python 3.8+

pip

🚀 Getting Started
Follow these steps to set up and run the application.

1. Project Structure
The project consists of two main Python files:

streamlit_frontend.py: The Streamlit frontend, handling user input and displaying the results.

sentiment_backend.py: The backend code containing the LangChain agent (workflow) definition.

2. Installation
First, install the necessary Python packages.

pip install -r requirements.txt

3. API Key Setup
You need an OpenAI API key to run the LLM models.

Create a file named .env in the project's root directory.

Add your API key to the file in the following format:

OPENAI_API_KEY="your-api-key-here"

4. Running the Application
Navigate to the directory containing streamlit_frontend.py and run the following command in your terminal:

streamlit run streamlit_frontend.py

Your web browser should automatically open to the Streamlit application. You can now enter a customer review and see the agent in action.

🧠 How the Agent Works
The core of this application is a StateGraph (workflow) that follows these steps:

Find Sentiment: The agent first classifies the review's sentiment (positive or negative).

Conditional Check: Based on the sentiment, the workflow either proceeds to generate a positive response or a negative diagnosis.

Positive Path: If the sentiment is positive, the LLM generates a grateful, generic response. The workflow then ends.

Negative Path: If the sentiment is negative, a second LLM call diagnoses the issue (e.g., 'Bug', 'angry', 'high'). This diagnosis is then used to generate a specific, empathetic response. The workflow then ends.

This structured approach ensures the agent's behavior is predictable and tailored to the review's content.