import streamlit as st
from sentiment_backend import workflow 

st.title("Review Sentiment Analysis")

# Get user input from a Streamlit 
input_text = st.text_area("Enter a customer review here:")

# Check if the user has entered any text
if st.button("Analyze") and input_text:
    
    # A separator for output
    st.markdown("---")
    # Create the initial_state dictionary
    initial_state = {'review': input_text}


    # Invoke your workflow to get the final output
    try:
        final_output = workflow.invoke(initial_state)

        # Extract sentiment
        sentiment = final_output["sentiment"]
    
        # Display the sentiment with a clear, colored box and emoji
        if sentiment == "negative":
            st.error(f"🔴 **Sentiment:** Negative")
            st.text(final_output["diagnosis"])
            
        else:
            st.success(f"🟢 **Sentiment:** Positive / Neutral")
            st.success("Your review sentiment is positive or neutral! No diagnosis is needed.")

        # Always display the generated reply in its own section
        st.subheader("Generated Reply") 
        st.text(final_output["response"])


    except  Exception as e:
        st.error(f"An error occurred: {e}")


    