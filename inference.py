import os
import json
import logging
import requests
from openai import OpenAI

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("Inference")

def log_event(tag, content):
    """Prints logs in the required [TAG] content format."""
    print(f"{tag} {content}")

def heuristic_agent(task_id, obs):
    """Fallback logic if LLM is not available."""
    services = {s["name"]: s for s in obs.get("services", [])}
    
    if task_id == "easy_recovery":
        if services.get("auth", {}).get("status") != "running":
            return {"action_type": "restart_service", "service_name": "auth"}
    
    elif task_id == "medium_scaling":
        if services.get("worker", {}).get("replicas", 0) < 5:
            return {"action_type": "scale_service", "service_name": "worker", "value": "5"}
            
    elif task_id == "hard_config":
        db = services.get("database", {})
        if db.get("health_path") != "/health":
            return {"action_type": "update_config", "service_name": "database", "value": "health_path=/health"}
        
    return {"action_type": "list_services"}

def run_inference():
    base_url = os.getenv("API_BASE_URL", "http://localhost:7860")
    model_name = os.getenv("MODEL_NAME", "gpt-4o")
    hf_token = os.getenv("HF_TOKEN") 
    
    client = None
    if hf_token:
        client = OpenAI(
            base_url=os.getenv("API_BASE_URL", "https://api-inference.huggingface.co/v1"),
            api_key=hf_token
        )

    tasks = ["easy_recovery", "medium_scaling", "hard_config"]
    
    for task_id in tasks:
        log_event("[START]", f"Starting task: {task_id}")
        resp = requests.post(f"{base_url}/reset?task_id={task_id}")
        obs = resp.json()
        
        done = False
        step_count = 0
        max_steps = 10
        
        while not done and step_count < max_steps:
            step_count += 1
            
            prompt = f"""
            You are an SRE agent. Task: {task_id}.
            Current Services: {json.dumps(obs.get('services'), indent=2)}
            Recent Logs: {obs.get('logs')}
            
            Respond only with a JSON object representing the action:
            {{ "action_type": "...", "service_name": "...", "value": "..." }}
            """

            try:
                if client:
                    chat_completion = client.chat.completions.create(
                        model=model_name,
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=150
                    )
                    action_json = chat_completion.choices[0].message.content
                    action_json = action_json.strip("`").replace("json", "").strip()
                    action_data = json.loads(action_json)
                else:
                    action_data = heuristic_agent(task_id, obs)
                resp = requests.post(f"{base_url}/step", json=action_data)
                obs = resp.json()
                done = obs.get("done", False)
                reward = obs.get("reward", 0.0)
                
                log_event("[STEP]", f"Step {step_count}: Action={action_data.get('action_type')} Reward={reward}")
                
            except Exception as e:
                log_event("[STEP]", f"Error in step {step_count}: {str(e)}")
                break

        log_event("[END]", f"Task {task_id} completed. Final Reward: {obs.get('reward', 0.0)}")

if __name__ == "__main__":
    run_inference()