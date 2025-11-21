import os
import json
import requests
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import joblib

#def chunk_embedding(text_list):

def chunk_embedding(text_list):
    r = requests.post(
        "http://localhost:11434/api/embed",
        json={"model": "bge-m3", "input": text_list}
    )

    embedding = r.json()["embeddings"]

    return embedding

print("function defined")



jsons = os.listdir("jsons")

chunk_list = []
chunk_id = 0

for json_file in jsons:

    with open(f"jsons/{json_file}") as f:
        content = json.load(f)

    print(f"Creating Embeddings for {json_file}")

    embeddings = chunk_embedding([c["Text"] for c in content["chunks"]])

    for i, chunk in enumerate(content["chunks"]):
        chunk['chunk_id'] = chunk_id
        chunk['embedding'] = embeddings[i]
        chunk_id += 1
        chunk_list.append(chunk)

    

print("It worked! I got chunk_list full of embeddings")
#print(chunk_list)

#NOW WE HAVE EMBEDDINGS, WHICH WE GONNA PUT IN DATAFRAME:

#GONNA SAVE THIS DF IN JOBLIB
df = pd.DataFrame.from_records(chunk_list) #[262 rows x 7 columns]
# print(df['embedding'].shape) #(262,)
# print(np.vstack(df['embedding'].shape)) #[[261]] #2-D array... A must requirement to find cosine similarity
# emb_matrix = np.vstack(df['embedding'].to_list())
# print(emb_matrix.shape) #(262, 1024) -> for 261 chunks, each 1024-dim


#.from_records() method is usually used with pandas (or sometimes NumPy structured arrays) to create a DataFrame from a list of dictionaries, tuples, or structured records.

# print(df)
# df.to_csv("back_up.csv", index = False)

joblib.dump(df,"embeddings.joblib")

# incomig_query = input("Ask a Question: ")
# question_embedding = chunk_embedding([incomig_query])[0] #Cuz i run i print the result and it was list os list containg embeddings only

# # print(question_embedding)
# # print(type(question_embedding)) #A list

# # Ollama's default embedding size is 1024 (for many models) 1: number of embeddings AND 1024: dimension of the model’s embedding space


# # print(question_embedding)

# #----FIND SIMILARATIES OF QUESTION EMBEDDING WITH OTHER EMBEDDINGS STEP:4

# similarities = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
# # First argument → NumPy array of shape (261, 1024)
# # Second argument: list containing a list: shape (1, 1024) after sklearn converts it And sklearn automatically converts lists into arrays.
# print(similarities)

# top_result = 3
# max_index = similarities.argsort()[::-1][:top_result]
# print(max_index)
# new_df = df.loc[max_index]
# print(new_df[['Title','Number','Text']])






