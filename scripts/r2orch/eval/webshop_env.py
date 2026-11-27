#!/usr/bin/env python3
"""WebShop environment service for the WebShop test.  Runs in the WebShop interpreter (Python 3.8, standard
library only besides the simulator); build the environment with webshop_setup.sh and start this with webshop_serve.sh.

  webshop_env.py --webshop DIR/WebShop --out episodes.jsonl [--port 18020] [--max-actions 16] [--seed 0]
                 [--products all|1000]

  GET  /health
  POST /episodes                {"task_id": "webshop/test-384"}        start the episode of a test task
  POST /episodes/<id>/step      {"action": "search[...]" | "click[...]"}

The service wraps the official text environment (WebAgentTextEnv, human goals) and adds two things only:

* an action limit: one task may take at most ``--max-actions`` (16) environment actions.  Every submitted action
  counts as one: search[...], click[...] including click[Buy Now], and also an action the page does not offer or
  the simulator rejects.  The limit is per task, whichever agent acts: a task has one episode per run of the
  service, and a second start of the same task is refused.  An episode that reaches the limit without a purchase
  ends with reward 0.
* an episode log: when an episode ends, one line is appended to ``--out`` with the task, the number of actions,
  whether a purchase was made and the reward the environment returned for it.  webshop_score.py reads this file.
  One log holds one evaluation run, so ``--out`` must not exist yet; a task whose episode never ends has no line
  and is scored as a failure.

Rewards come from the environment unchanged.  With the full product set the goal of every test task is checked
at start-up against data/r2orch/test/ood/webshop.jsonl (same product, same instruction).  ``--seed`` seeds the
simulator's random draws at construction (the price of a product listed with a price range, and the price limit
appended to each instruction).  All simulator calls run in the main thread; the HTTP threads only pass requests
to it.
"""
from __future__ import annotations

import argparse
import json
import queue
import random
import subprocess
import sys
import threading
import uuid
from concurrent.futures import Future
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
TASKS = REPO / "data/r2orch/test/ood/webshop.jsonl"
REVISION = "64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd"
PRICE_CLAUSE = ", and price lower than "


class RequestError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class Service:
    def __init__(self, args):
        revision = subprocess.run(
            ["git", "-C", str(args.webshop), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        if revision != REVISION:
            raise SystemExit("{} is at revision {}, expected {}".format(args.webshop, revision, REVISION))
        if args.out.exists():
            raise SystemExit("{} exists: one log holds one evaluation run, choose a new file".format(args.out))
        sys.path.insert(0, str(args.webshop))
        from web_agent_site.envs.web_agent_text_env import SimServer, WebAgentTextEnv
        from web_agent_site.utils import DEFAULT_FILE_PATH

        self.full = args.products == "all"
        if self.full != DEFAULT_FILE_PATH.endswith("items_shuffle.json"):
            raise SystemExit("--products {} does not match the product file {}".format(args.products, DEFAULT_FILE_PATH))
        self.environment = WebAgentTextEnv
        random.seed(args.seed)
        self.simulator = SimServer(
            "http://127.0.0.1:3000",
            DEFAULT_FILE_PATH,
            num_products=None if self.full else int(args.products),
            human_goals=True,
        )
        self.max_actions = args.max_actions
        self.seed = args.seed
        self.out = args.out
        self.jobs = queue.Queue()
        self.episodes = {}
        self.started = set()
        self.tasks = {}
        if self.full:
            for line in TASKS.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    goal = self.simulator.goals[row["goal_index"]]
                    text = goal["instruction_text"]
                    same_text = text == row["instruction"] or text.startswith(row["instruction"] + PRICE_CLAUSE)
                    if goal["asin"] != row["asin"] or not same_text:
                        raise SystemExit("goal {} of the simulator is not task {}".format(row["goal_index"], row["task_id"]))
                    self.tasks[row["task_id"]] = row
        self.out.write_text("")

    def submit(self, function, *args):
        future = Future()
        self.jobs.put((future, function, args))
        return future.result()

    def work(self):
        while True:
            future, function, args = self.jobs.get()
            try:
                future.set_result(function(*args))
            except Exception as error:  # noqa: BLE001  passed to the HTTP thread that asked
                future.set_exception(error)

    def health(self):
        return {
            "status": "ok",
            "revision": REVISION,
            "goals": len(self.simulator.goals),
            "test_tasks": len(self.tasks),
            "max_actions": self.max_actions,
            "seed": self.seed,
            "episodes_started": len(self.started),
        }

    def start(self, payload):
        if "task_id" in payload:
            row = self.tasks.get(payload["task_id"])
            if row is None:
                raise RequestError(HTTPStatus.NOT_FOUND, "unknown test task")
            task_id, goal_index = row["task_id"], row["goal_index"]
        elif not self.full and isinstance(payload.get("goal_index"), int):
            goal_index = payload["goal_index"]
            if not 0 <= goal_index < len(self.simulator.goals):
                raise RequestError(HTTPStatus.NOT_FOUND, "goal index out of range")
            task_id = "webshop/goal-{}".format(goal_index)
        else:
            raise RequestError(HTTPStatus.BAD_REQUEST, "give the task_id of a test task")
        if task_id in self.started:
            raise RequestError(HTTPStatus.CONFLICT, "this task already has its episode in this run")
        self.started.add(task_id)
        episode_id = uuid.uuid4().hex
        env = self.environment(observation_mode="text", server=self.simulator, session_prefix=episode_id + "_")
        # The constructor opens a session on a random goal; the episode runs on the task's own goal.
        self.simulator.user_sessions.pop(env.session, None)
        observation, _ = env.reset(session=goal_index)
        goal = self.simulator.user_sessions[env.session]["goal"]
        self.episodes[episode_id] = {
            "task_id": task_id,
            "goal_index": goal_index,
            "asin": goal["asin"],
            "env": env,
            "observation": observation,
            "actions": [],
        }
        return {
            "episode": episode_id,
            "task_id": task_id,
            "instruction": goal["instruction_text"],
            "observation": observation,
            "available_actions": env.get_available_actions(),
            "actions_left": self.max_actions,
        }

    def step(self, episode_id, payload):
        action = payload.get("action")
        if not isinstance(action, str):
            raise RequestError(HTTPStatus.BAD_REQUEST, "action must be a string: search[...] or click[...]")
        episode = self.episodes.get(episode_id)
        if episode is None:
            raise RequestError(HTTPStatus.NOT_FOUND, "unknown or finished episode")
        env = episode["env"]
        rejected = False
        try:
            observation, reward, done, _ = env.step(action)
        except Exception:  # noqa: BLE001  the simulator raises on some malformed actions; the action still counts
            observation, reward, done, rejected = episode["observation"], 0.0, False, True
        episode["observation"] = observation
        episode["actions"].append(action)
        steps = len(episode["actions"])
        purchased = bool(done)
        finished = purchased or steps >= self.max_actions
        result = {
            "observation": observation,
            "available_actions": {} if finished else env.get_available_actions(),
            "steps": steps,
            "actions_left": self.max_actions - steps,
            "done": finished,
            "purchased": purchased,
            "reward": float(reward) if purchased else 0.0,
            "rejected": rejected,
        }
        if finished:
            record = {
                "episode": episode_id,
                "task_id": episode["task_id"],
                "goal_index": episode["goal_index"],
                "asin": episode["asin"],
                "steps": steps,
                "max_actions": self.max_actions,
                "purchased": purchased,
                "reward": result["reward"],
                "termination": "purchase" if purchased else "action_limit",
                "seed": self.seed,
                "actions": episode["actions"],
            }
            with self.out.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            self.simulator.user_sessions.pop(env.session, None)
            del self.episodes[episode_id]
        return result


class Handler(BaseHTTPRequestHandler):
    service = None

    def do_GET(self):  # noqa: N802
        if self.path == "/health":
            self.reply(HTTPStatus.OK, self.service.submit(self.service.health))
        else:
            self.reply(HTTPStatus.NOT_FOUND, {"error": "unknown path"})

    def do_POST(self):  # noqa: N802
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(payload, dict):
                raise RequestError(HTTPStatus.BAD_REQUEST, "the request body must be a JSON object")
            parts = [part for part in self.path.split("/") if part]
            if parts == ["episodes"]:
                self.reply(HTTPStatus.OK, self.service.submit(self.service.start, payload))
            elif len(parts) == 3 and parts[0] == "episodes" and parts[2] == "step":
                self.reply(HTTPStatus.OK, self.service.submit(self.service.step, parts[1], payload))
            else:
                raise RequestError(HTTPStatus.NOT_FOUND, "unknown path")
        except RequestError as error:
            self.reply(error.status, {"error": str(error)})
        except ValueError:
            self.reply(HTTPStatus.BAD_REQUEST, {"error": "the request body is not valid JSON"})
        except Exception as error:  # noqa: BLE001
            self.reply(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "{}: {}".format(type(error).__name__, error)})

    def reply(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):  # noqa: A002
        return


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--webshop", type=Path, required=True, help="the WebShop checkout built by webshop_setup.sh")
    parser.add_argument("--out", type=Path, required=True, help="episode log of this run (JSON lines); must not exist")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18020)
    parser.add_argument("--max-actions", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--products", choices=("all", "1000"), default="all")
    args = parser.parse_args()
    args.webshop = args.webshop.resolve()
    args.out = args.out.resolve()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    service = Handler.service = Service(args)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print("WebShop service on http://{}:{}  {}".format(args.host, server.server_address[1], json.dumps(service.health())),
          flush=True)
    try:
        service.work()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
