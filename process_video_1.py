#Converts the videos to mp3(audio)

import os
import subprocess

files = os.listdir("Input_videos")
#print(files)

for file in files:
    print(file)
    # tutorial_no = file.split("-")[0].split("al ")[1]
    # print(tutorial_no)
    
    try:
        tutorial_no = file.split("-")[0].split("al ")[1]
        #print(f"Tutorial number: {tutorial_no}")
        filename = file.split("- ")[1].split(".")[0]
        print(tutorial_no,filename)
    except IndexError:
        print(f"Could not extract tutorial number from: {file}")

    subprocess.run(["ffmpeg", "-i", f"Input_videos/{file}", f"audios/{tutorial_no}_{filename}.mp3"])