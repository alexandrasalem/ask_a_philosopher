import torch

def single_query_response(question, model, tokenizer, prompt = "You are the ancient philosopher, Aristotle. Respond to this question as Aristotle would."):
    '''
    This function takes a question and a model and returns a single response.
    :param question: Text of the question.
    :param model: Loaded huggingface model.
    :param tokenizer: Loading huggingface tokenizer.
    :param prompt: Prompt for the model.
    :return: text of the response.
    '''
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": question},
    ]

    input_ids = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt"
    )

    input_ids = input_ids.to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **input_ids,
            max_new_tokens=512,
            do_sample=True,
        )

    text_output = tokenizer.decode(
    outputs[0][input_ids["input_ids"].shape[-1]:],
    skip_special_tokens=True
)
    return text_output
