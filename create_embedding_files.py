import json
import csv
import re
import torch
from transformers import AutoTokenizer, AutoModel

def grab_embedding(sentences, tokenizer, model):
    '''
    This function grabs a single embedding for a set of sentences and a provided tokenizer and model.
    :param sentences: list of sentences
    :param tokenizer: tokenizer model used
    :param model: transformer model used
    :return: embedding for the provided sentences
    '''
    rep_sentence = None
    count = 0
    for sentence in sentences:
        inputs = tokenizer(sentence, return_tensors="pt", padding=True)
        outputs = model(**inputs)

        last_hidden_state = outputs.last_hidden_state[:, -1, :] #outputs.pooler_output.detach().numpy().squeeze()
        last_hidden_state = torch.nn.functional.normalize(last_hidden_state, p=2, dim=1).squeeze()
        if rep_sentence is not None:
            rep_sentence = ((rep_sentence*count) + last_hidden_state)/(count+1)
            count += 1
        else:
            rep_sentence = last_hidden_state
            count+=1
    return rep_sentence

def create_corpus_reps(model, corpus_json, output_filename):
    '''
    This function creates a corpus representation for each sentence using a provided model name for huggingface.
    :param model: huggingface model name
    :param corpus_json: location of the json file
    :param output_filename: name of the output file
    :return: no return, writes the corpus representation to file
    '''
    with open(corpus_json, 'r') as file:
        data = json.load(file)

    corpus = [item['chapter_text'] for item in data]
    ids = [item['id'] for item in data]

    tokenizer = AutoTokenizer.from_pretrained(model)
    model = AutoModel.from_pretrained(model)

    chapter_lengths = []
    with open(output_filename, 'w') as csvfile:
        writer = csv.writer(csvfile)
        for i in range(len(corpus)):
            print(i)
            chapter_text = corpus[i]
            id = ids[i]
            chapter_split = re.split(r'[\!\?\.][ \n]', chapter_text)
            chapter_lengths.append(len(chapter_split))
            chapter_split = [item.lower() for item in chapter_split]
            last_hidden_states_avg = grab_embedding(chapter_split, tokenizer, model)
            writer.writerow([id]+last_hidden_states_avg.tolist())

create_corpus_reps("Octen/Octen-Embedding-0.6B", "aristotle.json", "aristotle_octen_small.csv")
create_corpus_reps("Octen/Octen-Embedding-0.6B", "confucius.json", "confucius_octen_small.csv")
