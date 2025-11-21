import whisper
import os
import json

model = whisper.load_model("tiny.en")

audios = os.listdir("audios")

for audio in audios:
    #print(audio)
    try:
        number = audio.split("_")[0]
        title = audio.split("_")[1][:-4]

        result = model.transcribe(f"audios/{audio}")

        chunks = []
        for segment in result["segments"]:
            chunks.append({"Number" : number,
                           "Title" : title,
                           "Start" : segment['start'], 
                           "End" : segment['end'],
                           "Text" : segment["text"]})
            
        chunks_with_metadata = {"chunks" : chunks, "Text" : result["text"]}
            
        json_filename = audio.rsplit(".",1)[0] + ".json"

        with open(f"jsons/{json_filename}", "w") as f:
            json.dump(chunks_with_metadata,f)

        

    except Exception as e:
        print(e, f" : for this {audio}")

    
print("Chunks are ready to fry let's go!!")
        
        