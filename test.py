import json
import time
import subprocess
import requests
import re
import os

# --- 1. Data Loading Functions ---

def load_models(filepath="models.json"):
    """Loads model definitions."""
    with open(filepath, 'r') as f:
        return json.load(f)

def load_test_prompts(filepath="prompts.json"):
    """Loads prompt metadata and reads file contents from path."""
    with open(filepath, 'r') as f:
        prompts = json.load(f)
    
    for prompt in prompts:
        with open(prompt['path'], 'r', encoding='utf-8') as pf:
            prompt['content'] = pf.read().strip()
            
    return prompts
    
def load_parameters(filepath="parameters.json"):
    """Loads test parameter definitions."""
    with open(filepath, 'r') as f:
        return json.load(f)

# --- 2. Server Management Functions ---

def start_llama_server(model, param):
    """Starts background llama-server process."""
    cmd = [
        "./llama-server", 
        "-m", model['path'],
        "--alias", model['name'],
        "-b", "2048",
        "-ub", "2048",
        "-t", "16",
        "-fa", "on",
        "-np", "1",
        "--load-mode", "mlock",
        "--host", "127.0.0.1",
        "--port", "8080"
    ]
    
    # Append custom parameter flags (e.g., --temperature 0.7)
    for pname, pvalue in param["parameters"].items():
        cmd.extend([pname, str(pvalue)])
    
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def wait_for_server_ready(health_url="http://127.0.0.1:8080/health", timeout=200):
    """Polls server endpoint until ready to save sleep time."""
    print("    ⏳ Waiting for server initialization...")
    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            res = requests.get(health_url, timeout=2)
            if res.status_code == 200:
                print(f"    🟢 Server ready in {time.time() - start_time:.1f}s")
                return True
        except requests.exceptions.RequestException:
            pass
        time.sleep(2)
    print("    ❌ Server startup timed out.")
    return False

def stop_llama_server(process):
    """Terminates server process."""
    print("    🛑 Stopping server process...")
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()

# --- 3. CLI Testing & Metric Parsing ---
def parse_metrics_from_logs(log_text):
    """Parses prefill/inference speeds and token counts from CLI logs."""
    prefill_match = re.search(r'(?:prefill|prompt speed)[:\s]+([\d.]+)\s*(?:tok/s|t/s)', log_text, re.IGNORECASE)
    inference_match = re.search(r'(?:eval|inference|gen speed)[:\s]+([\d.]+)\s*(?:tok/s|t/s)', log_text, re.IGNORECASE)
    
    # Matches "total tokens: X" or sums prompt + eval token counts if explicitly output by CLI
    total_tokens_match = re.search(r'(?:total tokens|tokens total|n_tokens)[:\s]+(\d+)', log_text, re.IGNORECASE)
    prompt_tokens_match = re.search(r'(?:prompt|input) tokens[:\s]+(\d+)', log_text, re.IGNORECASE)
    eval_tokens_match = re.search(r'(?:eval|output|generated) tokens[:\s]+(\d+)', log_text, re.IGNORECASE)
    
    total_tokens = 0
    if total_tokens_match:
        total_tokens = int(total_tokens_match.group(1))
    elif prompt_tokens_match or eval_tokens_match:
        p_tok = int(prompt_tokens_match.group(1)) if prompt_tokens_match else 0
        e_tok = int(eval_tokens_match.group(1)) if eval_tokens_match else 0
        total_tokens = p_tok + e_tok

    return {
        "prefill_tok_s": float(prefill_match.group(1)) if prefill_match else 0.0,
        "inference_tok_s": float(inference_match.group(1)) if inference_match else 0.0,
        "total_tokens": total_tokens
    }


def run_prompt_test(model, prompt):
    """Executes prompt via opencode CLI and captures stdout output and throughput metrics."""
    cmd = [
        "opencode", "run", "--yolo",
        "--model", model['name'],
        "--provider", "custom",
        "--endpoint", "http://localhost:8080/v1",
        "--prompt", prompt['content']
    ]

    start_time = time.time()

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
            timeout=300
        )
        
        time_to_completion = round(time.time() - start_time, 2)
        output_text = result.stdout.strip()
        combined_logs = result.stdout + "\n" + result.stderr
        
        metrics = parse_metrics_from_logs(combined_logs)
        metrics["time_to_completion_s"] = time_to_completion
        
        print(f"       📊 Metrics -> Prefill: {metrics['prefill_tok_s']} t/s | "
              f"Inference: {metrics['inference_tok_s']} t/s | "
              f"Total Tokens: {metrics['total_tokens']} | "
              f"Time: {metrics['time_to_completion_s']}s")
              
        return output_text, metrics

    except subprocess.CalledProcessError as e:
        time_to_completion = round(time.time() - start_time, 2)
        print(f"       ⚠️ OpenCode CLI error (code {e.returncode}): {e.stderr.strip()}")
        return f"Error: {e.stderr.strip()}", {
            "prefill_tok_s": 0.0,
            "inference_tok_s": 0.0,
            "total_tokens": 0,
            "time_to_completion_s": time_to_completion
        }
    except subprocess.TimeoutExpired:
        print("       ⚠️ OpenCode CLI command timed out after 300s")
        return "Error: Timeout", {
            "prefill_tok_s": 0.0,
            "inference_tok_s": 0.0,
            "total_tokens": 0,
            "time_to_completion_s": 300.0
        }

def save_result(model, prompt, param, result, metrics, output_file="results.jsonl"):
    """Saves completion response alongside speed metrics into JSON Lines file."""
    record = {
        "model_name": model['name'],
        "prompt_name": prompt['name'],
        "param_name": param['name'],
        "output": result,
        "metrics": metrics,
        "timestamp": time.time()
    }
    with open(output_file, 'a') as f:
        f.write(json.dumps(record) + "\n")

# --- 4. Main Loop with Detailed Console Logging ---

def main():
    print("=" * 65)
    print(" 🚀 STARTING OPENCODE LLM BENCHMARK SUITE")
    print("=" * 65)
    
    models = load_models() 
    prompts = load_test_prompts() 
    parameters = load_parameters() 
    
    total_models = len(models)
    total_params = len(parameters)
    total_prompts = len(prompts)
    total_runs = total_models * total_params * total_prompts
    
    print(f" 📂 Config Loaded: {total_models} Model(s) | {total_params} Param Set(s) | {total_prompts} Prompt(s)")
    print(f" 🎯 Planned Executions: {total_runs} total runs")
    print("=" * 65)
    
    suite_start_time = time.time()
    completed_runs = 0
    
    for m_idx, m in enumerate(models, 1):
        print(f"\n{"=" * 65}")
        print(f" 🤖 MODEL [{m_idx}/{total_models}]: {m['name']}")
        print(f"    Path: {m['path']}")
        print(f"{"=" * 65}")
        
        for p_idx, param in enumerate(parameters, 1):
            print(f"\n  ⚙️  CONFIG [{p_idx}/{total_params}]: {param['name']}")
            print(f"  {"-" * 61}")
            
            server_proc = start_llama_server(m, param)
            
            if wait_for_server_ready():
                for pr_idx, prompt in enumerate(prompts, 1):
                    completed_runs += 1
                    print(f"\n    [Run {completed_runs}/{total_runs}] 📝 Prompt [{pr_idx}/{total_prompts}]: {prompt['name']}")
                    
                    test_start = time.time()
                    result, metrics = run_prompt_test(m, prompt)
                    elapsed = time.time() - test_start
                    
                    save_result(m, prompt, param, result, metrics)
                    print(f"       ✅ Completed and saved in {elapsed:.2f}s")
            else:
                print(f"    ⚠️ Skipping prompts for this configuration due to server failure.")
            
            stop_llama_server(server_proc)
            print("    💤 Waiting 5s before next server launch...")
            time.sleep(5)

    total_elapsed = time.time() - suite_start_time
    minutes = int(total_elapsed // 60)
    seconds = int(total_elapsed % 60)

    print(f"\n{"=" * 65}")
    print(f" 🎉 ALL BENCHMARKS COMPLETED!")
    print(f" ⏱️ Total Time Elapsed: {minutes}m {seconds}s")
    print(f" 📊 Total Runs Executed: {completed_runs}/{total_runs}")
    print(f" 💾 Output File: results.jsonl")
    print(f"{"=" * 65}\n")

if __name__ == "__main__":
    main()