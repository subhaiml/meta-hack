import os
import logging
from typing import List, Dict, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("CloudSRE")

app = FastAPI(title="Cloud SRE Simulation Environment")

class ServiceState(BaseModel):
    name: str
    status: str
    cpu_usage: float
    memory_usage: float
    replicas: int
    health_path: str = "/health"
    uptime: int = 0

class Action(BaseModel):
    action_type: str
    service_name: Optional[str] = None
    value: Optional[str] = None

class Observation(BaseModel):
    services: List[ServiceState]
    logs: str
    message: str
    done: bool = False
    reward: float = 0.0

class CloudEnv:
    def __init__(self):
        self.services: Dict[str, ServiceState] = {}
        self.logs: List[str] = []
        self.current_task: str = ""
        self.steps: int = 0
        self.reset("easy_recovery")

    def reset(self, task_id: str):
        self.current_task = task_id
        self.steps = 0
        self.logs = ["Environment initialized."]
        self.services = {
            "api": ServiceState(name="api", status="running", cpu_usage=12.5, memory_usage=256, replicas=2),
            "auth": ServiceState(name="auth", status="running", cpu_usage=5.0, memory_usage=128, replicas=1),
            "database": ServiceState(name="database", status="running", cpu_usage=45.0, memory_usage=1024, replicas=1),
            "worker": ServiceState(name="worker", status="running", cpu_usage=85.0, memory_usage=512, replicas=1),
        }
        if task_id == "easy_recovery":
            self.services["auth"].status = "stopped"
            self.logs.append("CRITICAL: Service 'auth' is down.")
        return self._get_obs()

    def _get_obs(self, message: str = "") -> Observation:
        reward, done = self.evaluate()
        return Observation(services=list(self.services.values()), logs="\n".join(self.logs[-5:]), message=message, done=done, reward=reward)

    def step(self, action: Action) -> Observation:
        self.steps += 1
        msg = f"Executed {action.action_type}"
        if action.action_type == "restart_service" and action.service_name in self.services:
            self.services[action.service_name].status = "running"
            msg = f"Service {action.service_name} restarted."
        return self._get_obs(msg)

    def evaluate(self) -> tuple[float, bool]:
        if self.current_task == "easy_recovery" and self.services["auth"].status == "running":
            return 1.0, True
        return 0.0, False

# --- API Routes ---
env = CloudEnv()

@app.post("/reset")
async def reset(task_id: str = "easy_recovery"):
    return env.reset(task_id)

@app.post("/step")
async def step(action: Action):
    return env.step(action)

@app.get("/state")
async def state():
    return env._get_obs("Current state.")

@app.get("/")
async def root():
    return {"message": "OpenEnv SRE Simulation is running"}

def main():
    uvicorn.run(app, host="0.0.0.0", port=7860)

if __name__ == "__main__":
    main()