import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import requests
import joblib


def chunk_embedding(text_list):
    r = requests.post(
        "http://localhost:11434/api/embed",
        json={"model": "bge-m3", "input": text_list}
    )

    embedding = r.json()["embeddings"]

    return embedding

print("function defined")

# https://ollama.readthedocs.io/en/api/#durations (for the post- code)

def infernce(prompt):
    r = requests.post(
    "http://localhost:11434/api/generate", 
    json={"model": "llama3.2", "prompt": prompt, "stream" : False}
    )
    #"model": "deepseek-r1"

    response = r.json()
    return response


df = joblib.load("embeddings.joblib")


incomig_query = input("Ask a Question: ")
question_embedding = chunk_embedding([incomig_query])[0] #Cuz i run i print the result and it was list os list containg embeddings only

# print(question_embedding)
# print(type(question_embedding)) #A list

# Ollama's default embedding size is 1024 (for many models) 1: number of embeddings AND 1024: dimension of the model’s embedding space


# print(question_embedding)

#----FIND SIMILARATIES OF QUESTION EMBEDDING WITH OTHER EMBEDDINGS STEP:4

similarities = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
# First argument → NumPy array of shape (261, 1024)
# Second argument: list containing a list: shape (1, 1024) after sklearn converts it And sklearn automatically converts lists into arrays.
#print(similarities)

top_result = 5
max_index = similarities.argsort()[::-1][:top_result]
#print(max_index)
new_df = df.loc[max_index]
# print(new_df[['Title','Number','Text']])

prompt = f''' W3Cschool is teaching python basics in this course. Here are video subtitle chunks containig video title, video number, start time in seconds, end time in seconds, the text of that time:

{new_df[['Title','Number','Text','Start','End']].to_json(orient = "records")}

-------------------------

"{incomig_query}"
User asked this quetion related to the video chunks, you have to answer in human way (dont mention the above format, it's just for you) where and howmuch content is taught in which video (and at what timestamp) and guide user to go to that particular video. If user asks unrelated question, tell them that you can only answer question related to the course.

'''

#orient = "records" : gives list of dicts

with open("prompt.txt", "w") as f:
    f.write(prompt)

response = infernce(prompt)["response"]
print(response)

with open("response.txt", "w") as f:
    f.write(response)

# for index, item in new_df.iterrows():
#     print(index, item["Title"], item["Number"], item["Text"], item["Start"], item["End"])