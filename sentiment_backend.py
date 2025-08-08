from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from typing import TypedDict, Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# 1. Load environment variables, including your OpenAI API key
load_dotenv()

# 2. Initialize the LLM. Using 'gpt-4o-mini' for a cost-effective and fast option
model = ChatOpenAI(model='gpt-4o-mini')


# 3. --- Pydantic Schemas for Structured Output ---
# These classes define the exact JSON format the LLM must return.
class SentimentSchema(BaseModel):
    """Schema for classifying the sentiment of a review."""    
    sentiment: Literal["positive", "negative"] = Field(description='Sentiment of the review')


# Attaches the schema to the LLM, forcing the output to match this structure.
structured_model = model.with_structured_output(SentimentSchema)


class DiagnosisSchema(BaseModel):
    """Schema for diagnosing a negative review."""
    issue_type: Literal["UX", "Performance", "Bug", "Support", "Other"] = Field(description='The category of issue mentioned in the review')
    tone: Literal["angry", "frustrated", "disappointed", "calm"] = Field(description='The emotional tone expressed by the user')
    urgency: Literal["low", "medium", "high"] = Field(description='How urgent or critical the issue appears to be')

# Attaches the second schema to the LLM for the diagnosis step.
structured_model2 = model.with_structured_output(DiagnosisSchema)


# 4. --- State Management for the LangGraph Workflow ---
# TypedDict defines the data structure that gets passed and updated between each node in the graph.
# Each function will receive and return an instance of this state.

class ReviewState(TypedDict):
    """Represents the state of the review analysis workflow."""
    review: str
    sentiment: Literal["positive", "negative"]
    diagnosis: dict
    response: str

# 5. --- Nodes of the LangGraph Workflow ---
# These are the functions that will be executed as part of the graph.

def find_sentiment(state: ReviewState):
    """Node 1: Calls the LLM to determine the sentiment of the review."""
    prompt = f'For the following review find out the sentiment \n {state["review"]}'
    sentiment = structured_model.invoke(prompt).sentiment

    return {'sentiment': sentiment}

def check_sentiment(state: ReviewState) -> Literal["positive_response", "run_diagnosis"]:
    """Conditional Edge: Decides the next step based on the sentiment."""

    if state['sentiment'] == 'positive':
        return 'positive_response'
    else:
        return 'run_diagnosis'
    
def positive_response(state: ReviewState):
    """Node 2: Generates a friendly response for positive reviews."""

    prompt = f"""Write a warm thank-you message in response to this review:
    \n\n\"{state['review']}\"\n"""    
    response = model.invoke(prompt).content
    return {'response': response}

def run_diagnosis(state: ReviewState):
    """Node 3: Calls the LLM to diagnose a negative review."""

    prompt = f"""Diagnose this negative review:\n\n{state['review']}\n"
    "Return issue_type, tone, and urgency.
"""
    response = structured_model2.invoke(prompt)

    return {'diagnosis': response.model_dump()}

def negative_response(state: ReviewState):
    """Node 4: Generates an empathetic response for negative reviews."""
    diagnosis = state['diagnosis']

    prompt = f"""You are a support assistant.
The user had a '{diagnosis['issue_type']}' issue, sounded '{diagnosis['tone']}', and marked urgency as '{diagnosis['urgency']}'.
Write an empathetic, helpful resolution text message.
"""
    response = model.invoke(prompt).content

    return {'response': response}

# 6. --- Graph Definition ---
# This is where the workflow is defined.

graph = StateGraph(ReviewState)

# Add all the functions as nodes in the graph.
graph.add_node('find_sentiment', find_sentiment)
graph.add_node('positive_response', positive_response)
graph.add_node('run_diagnosis', run_diagnosis)
graph.add_node('negative_response', negative_response)

# The graph always starts by running the 'find_sentiment' node.
graph.add_edge(START, 'find_sentiment')

# Add a conditional edge from 'find_sentiment'. The `check_sentiment` function
# will determine which node to go to next based on its return value.
graph.add_conditional_edges('find_sentiment', check_sentiment)

# If the sentiment is positive, the graph goes to 'positive_response' and then ends.
graph.add_edge('positive_response', END)

# If the sentiment is negative, the graph goes to 'run_diagnosis', then 'negative_response', and then ends.
graph.add_edge('run_diagnosis', 'negative_response')
graph.add_edge('negative_response', END)

# Compile the graph into a runnable workflow.
workflow = graph.compile()


#test scenarios:
#intial_state={'review': "I’ve been trying to log in for over an hour now, and the app keeps freezing on the authentication screen. I even tried reinstalling it, but no luck. This kind of bug is unacceptable, especially when it affects basic functionality."}
#final_response = workflow.invoke(intial_state)




