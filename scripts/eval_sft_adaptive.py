import os
import sys
import time
import argparse
import json
from tqdm import tqdm

from modeling_llama_inference_adaptive import MultiHeadLlamaForCausalLM, LlamaForCausalLM
from transformers import AutoTokenizer
import numpy as np
import torch
import datasets

from safetensors.torch import save_file

# set visible GPU
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"


def save_key_value_cache(tokenizer, inputs, past_key_values, NUM_LAYER=32, merge_heads=False):
    per_layer_key_states = []
    per_layer_value_states = []
    batch_size, num_heads, seq_len, embed_size_per_head = past_key_values[0][0].shape
    for idx, past_key_value in enumerate(past_key_values):
        if merge_heads:
            per_layer_key_states.append(past_key_value[0][0].cpu().transpose(0, 1).contiguous().view(seq_len, num_heads * embed_size_per_head)[inputs["input_ids"][0].shape[-1]:].float().numpy())
            per_layer_value_states.append(past_key_value[1][0].cpu().transpose(0, 1).contiguous().view(seq_len, num_heads * embed_size_per_head)[inputs["input_ids"][0].shape[-1]:].float().numpy())
        else:
            per_layer_key_states.append(past_key_value[0][0].cpu().transpose(0, 1)[inputs["input_ids"][0].shape[-1]:].float().numpy())
            per_layer_value_states.append(past_key_value[1][0].cpu().transpose(0, 1)[inputs["input_ids"][0].shape[-1]:].float().numpy())
        # print(f'layer {idx + 1} key states shape: {per_layer_key_states[idx].shape}')
        # print(f'layer {idx + 1} value states shape: {per_layer_value_states[idx].shape}')
    
    # per_layer_key_states = np.asarray(per_layer_key_states)
    # per_layer_value_states = np.asarray(per_layer_value_states)
    # print(f'per_layer_key_states shape: {per_layer_key_states.shape}')
    # print(f'per_layer_value_states shape: {per_layer_value_states.shape}')
    # np.save('per_layer_key_states.npy', per_layer_key_states)
    # np.save('per_layer_value_states.npy', per_layer_value_states)


def save_early_exit_layer_logits(tokenizer, logits_dict_seq, NUM_LAYER=32, do_save=False):
    for seq_i in range(len(logits_dict_seq)):
        for layer_i in logits_dict_seq[seq_i]:
            logits_dict_seq[seq_i][layer_i] = logits_dict_seq[seq_i][layer_i].cpu()

    print(f'logits_dict_seq length: {len(logits_dict_seq)}')
    print(f'how many layers: {len(logits_dict_seq[0])}: {list(logits_dict_seq[0].keys())}')
    print(f'shape of each layer: {logits_dict_seq[0][0].shape}')

    per_layer_logits_seq = {}
    for seq_i in logits_dict_seq:
        for layer_i, layer_logits in seq_i.items():
            if layer_i not in per_layer_logits_seq:
                per_layer_logits_seq[layer_i] = []
            per_layer_logits_seq[layer_i].append(layer_logits[0,:])

    # convert to tensor
    for layer_i in per_layer_logits_seq:
        per_layer_logits_seq[layer_i] = torch.stack(per_layer_logits_seq[layer_i], dim=0)

    print(f'length of per_layer_logits_seq: {len(per_layer_logits_seq)}')
    print(f'shape of per_layer_logits_seq[0]: layer {list(per_layer_logits_seq.keys())[0]}: {per_layer_logits_seq[0].shape}')

    per_layer_tokens_seq = {}
    for layer_i in per_layer_logits_seq:
        per_layer_tokens_seq[layer_i] = torch.argmax(per_layer_logits_seq[layer_i], dim=-1)
    

    per_layer_max_probs_seq = {}
    for layer_i in per_layer_logits_seq:
        per_layer_max_probs_seq[layer_i] = torch.max(torch.nn.functional.softmax(per_layer_logits_seq[layer_i], dim=-1), dim=-1).values.numpy()

    per_layer_probs_aligned_to_last_layer = {}
    for layer_i in per_layer_logits_seq:
        per_layer_probs_aligned_to_last_layer[layer_i] = np.zeros_like(per_layer_max_probs_seq[layer_i])
        for idx in range(per_layer_logits_seq[layer_i].shape[0]):
            per_layer_probs_aligned_to_last_layer[layer_i][idx] = torch.nn.functional.softmax(per_layer_logits_seq[layer_i], dim=-1)[idx, per_layer_tokens_seq[NUM_LAYER][idx]].numpy()
    
    # print(f'last layer probs of per_layer_max_probs_seq: {per_layer_max_probs_seq[NUM_LAYER]}')            
    # print(f'last layer probs of per_layer_probs_aligned_to_last_layer: {per_layer_probs_aligned_to_last_layer[NUM_LAYER]}')
    
    per_layer_probs_aligned_to_last_layer[-1] = tokenizer.convert_ids_to_tokens(per_layer_tokens_seq[NUM_LAYER])

    print(f'last layer decoded: {tokenizer.decode(per_layer_tokens_seq[NUM_LAYER], skip_special_tokens=True)}')
    print(f'last layer tokens: {tokenizer.convert_ids_to_tokens(per_layer_tokens_seq[NUM_LAYER])}')
    
    for i in range(4, 32, 4):
        print(f'Layer {i} decoded: {tokenizer.decode(per_layer_tokens_seq[i], skip_special_tokens=True)}')
    print(f'Layer 30 decoded: {tokenizer.decode(per_layer_tokens_seq[30], skip_special_tokens=True)}')

    if do_save:
        np.save('per_layer_probs_aligned_to_last_layer.npy', per_layer_probs_aligned_to_last_layer)

    per_layer_max_logits_seq = {}
    for layer_i in per_layer_logits_seq:
        per_layer_max_logits_seq[layer_i] = torch.max(per_layer_logits_seq[layer_i], dim=-1).values.numpy()
    
    per_layer_logits_aligned_to_last_layer = {}
    for layer_i in per_layer_logits_seq:
        per_layer_logits_aligned_to_last_layer[layer_i] = np.zeros_like(per_layer_max_logits_seq[layer_i])
        for idx in range(per_layer_logits_seq[layer_i].shape[0]):
            per_layer_logits_aligned_to_last_layer[layer_i][idx] = per_layer_logits_seq[layer_i][idx, per_layer_tokens_seq[NUM_LAYER][idx]].numpy()
    
    # print(f'last layer logits of per_layer_max_logits_seq: {per_layer_max_logits_seq[NUM_LAYER]}')
    # print(f'last layer logits of per_layer_logits_aligned_to_last_layer: {per_layer_logits_aligned_to_last_layer[NUM_LAYER]}')

    per_layer_logits_aligned_to_last_layer[-1] = tokenizer.convert_ids_to_tokens(per_layer_tokens_seq[NUM_LAYER])

    if do_save:
        np.save('per_layer_logits_aligned_to_last_layer.npy', per_layer_logits_aligned_to_last_layer)

def generate(model, tokenizer, prompts, args, mode, threshold, num_runs=1):

    model.generation_config.pad_token_id = tokenizer.eos_token_id # this will pad the output from the right size for batch generation

    # print the device map
    # print(f'\n\n====device map: {model.hf_device_map}')

    formatted_prompts = [tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True) for prompt in prompts]

    inputs = tokenizer(formatted_prompts, padding="longest", return_tensors="pt", add_special_tokens=False)
    inputs = {key: val.to(model.device) for key, val in inputs.items()}

    print(f'inputs: {inputs["input_ids"].shape}')

    times = []
    for _ in range(1 + num_runs):
        # torch.cuda.synchronize()
        # start_time = time.time()
        start_time = time.perf_counter()
        outputs = model.generate(
            **inputs,
            max_new_tokens=args.max_tokens,
            eos_token_id=[
                tokenizer.eos_token_id,
                tokenizer.convert_tokens_to_ids("<|eot_id|>")
                ],
            do_sample=False,
            temperature=None,
            top_p=None,
            return_dict_in_generate=True,
            output_logits=False, # only for analysis
            output_hidden_states=True,
            use_cache=True,
            enable_early_exit=True if mode == 'early_exit' else False,
            return_early_layer_logits=False,
            threshold=threshold
        )
        # torch.cuda.synchronize()
        # end_time = time.time()
        end_time = time.perf_counter()
        print(f'Generation time (model.generate): {end_time - start_time}s')
        times.append(end_time - start_time)

    times = times[1:]  # remove the first time because it's usually an outlier
    # times = [np.min(times)]  # use the minimum time to be consistent with the other scripts
    print(f'Average time: {round(np.mean(times), 3)}s ± {round(np.std(times), 3)}s')

    # num of new tokens
    num_new_tokens = outputs.sequences.shape[-1] - inputs["input_ids"].shape[-1]

    print(f'Number of new tokens: {num_new_tokens}')

    print(f'Number of early exit tokens: {outputs.early_exit_cnt}, Ratio: {100 * outputs.early_exit_cnt / num_new_tokens}%')
    print(f'Verification Success Rate ({outputs.success_verify_cnt} tokens): {100 * outputs.success_verify_cnt / (outputs.early_exit_cnt + 1e-20)}%')

    print(f'Inference time per token (ms/t): {1000 * np.mean(times) / num_new_tokens}')

    print(f'# of tokens per second (t/s): {num_new_tokens / np.mean(times)}')

    print(f'outputs: {outputs.keys()}')
    ##### past_key_values #####
    # save_key_value_cache(tokenizer, inputs, outputs.past_key_values)

    ##### Hidden States #####
    '''(new_token_len, num_layers + 1, [batch_size, input_len, hidden_size]), see https://huggingface.co/docs/transformers/v4.42.0/internal/generation_utils'''
    # hidden_states = outputs.hidden_states
    # print(f'hidden_states: {hidden_states}') # 
    # print(f'length of hidden_states: {len(hidden_states)}') 
    # print(f'length of hidden_states[0]: {len(hidden_states[0])}')
    # print(f'shape of hidden_states[0][0]: {hidden_states[0][0].shape}')

    ##### Logits #####
    # logits = outputs.logits # (new_token_len, [batch_size, vocab_size])
    # print(f'logits: {logits}') 
    # print(f'length of logits: {len(logits)}') 
    # print(f'shape of logits[0]: {logits[0].shape}')
    
    
    ##### Generated Tokens #####
    sequences = outputs.sequences
    print(f'sequences shape: {sequences.shape}')
    response = [seq[inputs["input_ids"][idx].shape[-1]:] for idx, seq in enumerate(sequences)]
    # print(f'response: {response[0]}')
    # np.save('response_early.npy', response[0].cpu().numpy())

    gen_text = tokenizer.batch_decode(response, skip_special_tokens=True)
    print(f'len of generated tokens: {response[0].shape}')

    for idx, prompt in enumerate(formatted_prompts):
        print(f"Prompt: {prompt!r}\nGenerated text: {gen_text[idx]!r}\n")

    ##### Early Exit Layer Logits ####
    # save_early_exit_layer_logits(tokenizer, outputs.early_exit_layer_logits, do_save=True)
    

def generate_multi(model, tokenizer, prompts_raw, args, mode, threshold):

    model.generation_config.pad_token_id = tokenizer.eos_token_id # this will pad the output from the right size for batch generation

    times = []
    n_tokens = []
    n_early_exit_tokens = []
    n_success_verify_tokens = []
    responses = []
    for prompt in tqdm(prompts_raw):
        prompts = [prompt]
        formatted_prompts = [tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True) for prompt in prompts]

        inputs = tokenizer(formatted_prompts, padding="longest", return_tensors="pt", add_special_tokens=False)
        inputs = {key: val.to(model.device) for key, val in inputs.items()}

        # print(f'inputs: {inputs["input_ids"].shape}')

        start_time = time.time()
        outputs = model.generate(
            **inputs,
            max_new_tokens=args.max_tokens,
            eos_token_id=[
                tokenizer.eos_token_id,
                tokenizer.convert_tokens_to_ids("<|eot_id|>")
                ],
            do_sample=False,
            temperature=None,
            top_p=None,
            return_dict_in_generate=True,
            output_logits=False,
            use_cache=True,
            enable_early_exit=True if mode == 'early_exit' else False,
            return_early_layer_logits=False,
            threshold=threshold
        )
        time_elapsed = time.time() - start_time
        times.append(time_elapsed)

        num_new_tokens = outputs.sequences.shape[-1] - inputs["input_ids"].shape[-1]
        n_tokens.append(num_new_tokens)

        n_early_exit_tokens.append(outputs.early_exit_cnt)
        n_success_verify_tokens.append(outputs.success_verify_cnt)

        ##### Generated Tokens #####
        sequences = outputs.sequences
        response = [seq[inputs["input_ids"][idx].shape[-1]:] for idx, seq in enumerate(sequences)]

        gen_text = tokenizer.batch_decode(response, skip_special_tokens=True)
        responses.append(gen_text[0])

    avg_time = round(np.mean(times), 3)
    avg_time_std = round(np.std(times), 3)
    total_time = round(np.sum(times), 3)
    print(f'Average time: {avg_time}s ± {avg_time_std}s, Total time: {total_time}s')

    avg_n_tokens = round(np.mean(n_tokens), 3)
    avg_n_tokens_std = round(np.std(n_tokens), 3)
    total_n_tokens = round(np.sum(n_tokens), 3)
    total_n_early_exit_tokens = round(np.sum(n_early_exit_tokens), 3)
    print(f'Average num of new tokens: {avg_n_tokens} ± {avg_n_tokens_std}, Total num of new tokens: {total_n_tokens}')

    inference_time_per_token = 1000 * np.sum(times) / np.sum(n_tokens)
    print(f'Inference time per token (ms/t): {inference_time_per_token}')

    print(f'# of tokens per second (t/s): {np.sum(n_tokens) / np.sum(times)}')

    early_exit_ratio = total_n_early_exit_tokens / total_n_tokens
    success_verify_ratio = np.sum(n_success_verify_tokens) / (total_n_early_exit_tokens + 1e-20)

    result_dict = {'n_examples': len(prompts_raw), 'avg_time (s)': avg_time, 'total_time (s)': total_time, 'avg_n_tokens': avg_n_tokens, 'total_n_tokens': int(total_n_tokens), 'inference_time_per_token (ms)': inference_time_per_token, 'total_early_exit_tokens': int(total_n_early_exit_tokens), 'early_exit_ratio': early_exit_ratio, 'success_verify_ratio': success_verify_ratio}

    
    return result_dict, responses


def save_shortcuts_weights(model, save_path):
    state_dict = model.hidden_state_shortcuts.state_dict()
    cpu_state_dict = {f'hidden_state_shortcuts.{k}': v.cpu() for k, v in state_dict.items()}
    print(f'state_dict: {cpu_state_dict}')
    for k in cpu_state_dict:
        print(f'{k} shape: {cpu_state_dict[k].shape}')
        print(f'Sum of {k}: {cpu_state_dict[k].sum()}')
    
    save_file(cpu_state_dict, save_path, metadata={'format': 'pt'})

def eval_benchmarks(model, prefix, dataset, tokenizer, args, task, mode, threshold, n_samples=None):
    # dataset = datasets.load_dataset(f'meng-lab/Llama-3.1-70B-Instruct-{task}')

    # with open(f'/scratch/gpfs/DANQIC/ym0081/PipeDec/datasets/Llama-3.1-8B-Instruct-{task}/test.json', 'r') as f:
    #     data = json.load(f)
    #     prompts = [d['prompt'] for d in data[:n_samples]]
    
    if n_samples is None:
        prompts = [d['prompt'] for d in dataset['test']]
        n_samples = len(prompts)
    else:
        prompts = [d['prompt'] for d in dataset['test']][:n_samples]

    result_dict, responses = generate_multi(model, tokenizer, prompts, args, mode, threshold)

    os.makedirs(f'results/adaptive/{task}/speedup', exist_ok=True)
    with open(f'results/adaptive/{task}/speedup/{prefix}_{n_samples}.json', 'w') as f:
        f.write(json.dumps(result_dict, indent=4))

    new_data = []
    os.makedirs(f'results/adaptive/{task}/generations', exist_ok=True)
    with open(f'results/adaptive/{task}/generations/{prefix}_{n_samples}.json', 'w') as f:
        for idx, prompt in enumerate(prompts):
            new_data.append({'prompt': prompt, 'response': responses[idx]})
        json.dump(new_data, f, indent=4)


# CUDA_VISIBLE_DEVICES=0 python eval_sft_adaptive.py
if __name__ == "__main__":
    parser = argparse.ArgumentParser()  
    # parser.add_argument('--model_name_or_path', type=str, default='meta-llama/Meta-Llama-3.1-8B-Instruct', help='name of the model in Hugging Face model hub or path to the model')
    # parser.add_argument('--model_name_or_path', type=str, default='meta-llama/Meta-Llama-3-8B-Instruct', help='name of the model in Hugging Face model hub or path to the model')
    # parser.add_argument('--model_name_or_path', type=str, default='meta-llama/CodeLlama-34b-Instruct-hf', help='name of the model in Hugging Face model hub or path to the model')
    
    parser.add_argument('--model_name_or_path', type=str, default='meng-lab/llama_3.1_8b_instruct_lr_5e-3_epoch_50', help='name of the model in Hugging Face model hub or path to the model')
    # parser.add_argument('--model_name_or_path', type=str, default='/p/llmresearch/tqf5qb/projects/PipeDec/checkpoint/new-CodeLlama-34b-Instruct-sft-5e-3-epoch-50-norm')

    parser.add_argument('--output_dir', type=str, help='Path to the output file')
    parser.add_argument('--cache_dir', type=str, default=None, help='Directory to cached models')
    parser.add_argument('--temperature', type=float, default=0, help='Temperature for sampling')
    parser.add_argument('--max_tokens', type=int, default=512, help='Maximum number of tokens')
    parser.add_argument('--max_instances', type=int, default=sys.maxsize)

    args = parser.parse_args()

    print(f'Loading model {args.model_name_or_path}...')

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, padding_side="left") # this will pad the input from the left side for batch generation

    tokenizer.pad_token = tokenizer.eos_token

    task = 'xsum'
    mode = 'early_exit' # 'vanilla' or 'early_exit'

    prefix = 'vanilla_' if mode == 'vanilla' else 'early_exit_'

    if prefix == 'vanilla_':
        model = MultiHeadLlamaForCausalLM.from_pretrained(
            args.model_name_or_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            cache_dir=args.cache_dir,
            low_cpu_mem_usage=True,
        )
    else:
        model = MultiHeadLlamaForCausalLM.from_pretrained(
            args.model_name_or_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            cache_dir=args.cache_dir,
            low_cpu_mem_usage=True,
        )

    # print(f'device map: {model.hf_device_map}')

    # save_shortcuts_weights(model, './shortcuts_weights.safetensors')

    dataset = datasets.load_dataset(f'meng-lab/Llama-3.1-8B-Instruct-{task}')
    # dataset = datasets.load_from_disk(f'/u/tqf5qb/dataset/{task}')
    prompts = [d['prompt'] for d in dataset['test']][16:17]

    # prompts = ['Summarize the following article in one sentence: ' + json.load(open('/scratch/gpfs/DANQIC/ym0081/PipeDec/datasets/Llama-3.1-8B-Instruct-xsum/test.json'))[17]['prompt']]

    # prompts = ['Summarize the following article in one sentence: The 33-year-old former Scotland Under-21 cap, who arrived from Yeovil Town in 2012, has signed until May 2017, with a further one-year option.\nMacLean has scored 11 goals in 23 games for the Premiership outfit this season.\nHe started out with Ranges and also spells with Scunthorpe United, Sheffield Wednesday, Cardiff City, Plymouth Argyle, Aberdeen, Oxford United and Cheltenham Town.\nMeanwhile, St Johnstone have sent two youth players on loan for the rest of the season, with  defender Neil Martyniuk joining Montrose in League Two and striker Greg Kerr spending time with Whitehill Welfare in the Lowland League.']

    # prompts = ["Who was the first American to win the Nobel Prize, in which year?"]

    generate(model, tokenizer, prompts, args, mode, threshold=0, num_runs=1)

    eval_benchmarks(model, prefix, dataset, tokenizer, args, task, mode, threshold=0, n_samples=50)
