from transformers import AutoTokenizer
from modeling_llama_inference import MultiHeadLlamaForCausalLM
from datasets import load_dataset
import time
from tqdm import tqdm
import wandb
import torch
import random
import logging
import argparse
import numpy as np

from transformers import set_seed

# set visible GPU
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# set seed for reproducibility
SEED = 42
set_seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

logger = logging.getLogger(__name__)

def prepare_data(
    example,
    tokenizer,
):
    formatted_prompts = [tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True) for prompt in prompts]

    return tokenizer([example['prompt']], padding=False, truncation=False)


def init_generate(model, max_new_tokens, pad_token_id, eos_token_id, enable_early_exit=True):
    prompts = ["Who was the first American to win the Nobel Prize, in which year?"]



def generate(model, inputs, max_new_tokens, pad_token_id, eos_token_id, enable_early_exit=True):
    start_time = time.time()
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        enable_early_exit=enable_early_exit,
        pad_token_id=pad_token_id,
        eos_token_id=eos_token_id,
        do_sample=False,
        temperature=None,
        top_p=None,
        return_dict_in_generate=False,
        output_logits=False, # only for analysis
        output_hidden_states=True,
        use_cache=True,
        return_early_layer_logits=False
    )
    end_time = time.time()
    return outputs, end_time - start_time

def main():
    logger.setLevel(logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="meng-lab/Llama-3.1-8B-Instruct-mbpp-humaneval")
    # parser.add_argument("--dataset", type=str, default="meng-lab/Llama-3.1-8B-Instruct-gsm8k")
    # parser.add_argument("--dataset", type=str, default="meng-lab/Llama-3.1-8B-Instruct-xsum")

    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    args = parser.parse_args()

    checkpoint = "meng-lab/llama_3.1_8b_instruct_lr_5e-3_epoch_50"

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    raw_dataset = load_dataset(args.dataset, split=args.split)

    model = MultiHeadLlamaForCausalLM.from_pretrained(
        checkpoint,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )

    dataset = raw_dataset.map(
        prepare_data,
        batched=False,
        fn_kwargs={"tokenizer": tokenizer},
        remove_columns=["messages"],
        num_proc=6,
    )
    dataset.set_format(device=model.device, type='torch', columns=['input_ids', 'attention_mask'])

    wandb.init(project="para-decode", name="generation-speed-test")
    total_time = 0
    total_time_no_assistant = 0
    total_generated_tokens = 0
    total_generated_tokens_no_assistant = 0

    stop_criteria = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|eot_id|>")]
    for inputs in tqdm(dataset):
        num_input_tokens = inputs["input_ids"].shape[1]
        # --- ParaDecode ---
        outputs, cost_time = generate(model, inputs, args.max_new_tokens, tokenizer.eos_token_id, stop_criteria, enable_early_exit=True)
        total_time += cost_time
        # print("tokens with assistant model\n", tokenizer.batch_decode(outputs, skip_special_tokens=True))
        num_output_tokens = outputs.shape[1]
        # print("generated tokens:", num_output_tokens - num_input_tokens)
        total_generated_tokens += (num_output_tokens - num_input_tokens)
        # print("Average time per token with assistant model:", total_time / total_generated_tokens * 1000, "ms")

        # --- Vanilla ---
        outputs, cost_time = generate(model, inputs, args.max_new_tokens, tokenizer.eos_token_id, stop_criteria, enable_early_exit=False)
        total_time_no_assistant += cost_time
        # print("tokens without assistant model\n", tokenizer.batch_decode(outputs, skip_special_tokens=True))
        num_output_tokens = outputs.shape[1]
        total_generated_tokens_no_assistant += num_output_tokens - num_input_tokens
        # print("Average time per token without assistant model:", total_time_no_assistant / total_generated_tokens_no_assistant * 1000, "ms")

        wandb.log({
            "total_time": total_time,
            "total_generated_tokens": total_generated_tokens,
            "total_time_no_assistant": total_time_no_assistant,
            "total_generated_tokens_no_assistant": total_generated_tokens_no_assistant,
            "average_time_per_token_with_assistant": total_time / total_generated_tokens * 1000,
            "average_time_per_token_no_assistant": total_time_no_assistant / total_generated_tokens_no_assistant * 1000,
        })

        # assert total_generated_tokens_no_assistant == total_generated_tokens, f"total_generated_tokens_no_assistant={total_generated_tokens_no_assistant}, total_generated_tokens={total_generated_tokens}"
    print("Total time and tokens with assistant model:", total_time, total_generated_tokens)
    print("Total time and tokens without assistant model:", total_time_no_assistant, total_generated_tokens_no_assistant)
    wandb.finish()
    # print(tokenizer.batch_decode(outputs, skip_special_tokens=True))

if __name__ == "__main__":
    main()