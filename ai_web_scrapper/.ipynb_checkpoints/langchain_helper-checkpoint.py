from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# Create a prompt template
template = (
    "You are tasked with extracting specific information from the following text content: {dom_content}. "
    "Please follow these instructions carefully: \n\n"
    "1. **Extract Information:** Only extract the information that directly matches the provided description: {parse_description} "
    "2. **No Extra Content:** Do not include any additional text, comments, or explanations in your response. "
    "3. **Empty Response:** If no information matches the description, return an empty string ('')."
    "4. **Direct Data Only:** Your output should contain only the data that is explicitly requested, with no other text."
)

# Initialize the model
model = ChatOpenAI(model='gpt-4.1-nano', temperature=0)

def parse_with_openai(dom_chunks, parse_description):

    # Create a prompt using the template above
    prompt = ChatPromptTemplate.from_template(template)

    # Create a langchain chain
    chain = prompt | model

    # Create an empty list to store responses from every batch
    parsed_results = []

    # Go through each DOM chunk one by one
    for i, chunk in enumerate(dom_chunks, start=1):

        # Invoke the chain and get the response from the model
        response = chain.invoke({
            "dom_content": chunk,
            "parse_description": parse_description
        })

        # Log the batch processed in terminal
        print(f"Parsed batch {i} of {len(dom_chunks)} batches")

        # Add the response to the parsed results
        parsed_results.append(response.content)

    return "\n".join(parsed_results)



