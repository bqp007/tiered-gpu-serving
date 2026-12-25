"""Pretend machines, copies and Traefik: what tgs-machine and HTTP answer in the fleet of the example settings."""

import json
from datetime import UTC, datetime, timedelta

import yaml

from tgs.commands.files import copy_compose_file, machine_files, version
from tgs.connections.observer import MachineError
from tgs.settings import managed


class World:
    def __init__(self, company, deployments, now=None):
        self.company, self.deployments, self.now = company, deployments, now or datetime.now(UTC)
        self.files = machine_files(company, deployments, {n: "key" for n, d in deployments.items() if d.sleep_groups})
        self.settings = {
            address: json.loads(files["machine.json"])
            for address, files in self.files.items()
            if "machine.json" in files
        }
        self.versions = {  # of the compose files, the same on all machines
            name: "a-teams-own" if d.compose_file else version(copy_compose_file(company, d))
            for name, d in managed(deployments).items()
        }
        self.copies = {address: [] for address, given in self.settings.items() if "devices" in given}
        self.routes = {address: {} for address, given in self.settings.items() if "routes" in given}
        self.silent = set()  # addresses, servers or pages that do not answer
        self.up = {f"http://gpu-{m}:{port}" for m, port in (("c.internal", 9030), ("d.internal", 9000))}  # for Traefik
        self.busy = {}  # by address: devices in use by something else
        self.requests = []
        self.in_progress = 3  # requests in each copy
        self.answers_as = None  # another model on the ports of all copies
        self.loading = set()  # URLs where tgs-gpu starts vLLM again

    def add(self, address, devices=("0",), deployment="chat-large", state="running", age_minutes=60, current=True):
        started = (self.now - timedelta(minutes=age_minutes)).strftime("%Y-%m-%dT%H:%M:%S.123456789Z")
        port = self.company.port(devices[0])
        entry = {"deployment": deployment, "current": current, "devices": list(devices), "port": port, "state": state}
        self.copies[address].append(entry | {"started_at": started})
        return f"http://{address}:{port}"

    def route_to(self, *urls, deployment="chat-large", limit=24):
        for routes in self.routes.values():
            routes[deployment] = (list(urls), len(urls) * limit)

    def ask(self, user, address, request):
        if address in self.silent:
            raise MachineError(f"{address}: no answer")
        if request == "list":
            return {"copies": self.copies[address], "busy": self.busy.get(address, [])}
        if request == "config":
            return self.settings[address] | {"versions": self.versions}
        self.requests.append((address, request))
        what, name, *rest = request.split()
        if what == "route":
            self.routes[address][name] = (rest[1:], int(rest[0]))
        elif what == "start":
            self.add(address, tuple(rest[0].split(",")), name, age_minutes=0)
        else:
            self.copies[address][:] = [c for c in self.copies[address] if c["devices"][0] != rest[0]]
            return {"log": "its last words"}
        return {}

    def get(self, url):
        address = url.split("/")[2].split(":")[0]
        server = url.rsplit("/", 1)[0]
        if {address, server, url} & self.silent:
            return None
        if url.endswith("/health"):
            return None if server in self.loading else ""
        if url.endswith("/metrics"):
            port = int(url.split("/")[2].split(":")[1])
            name = next(c["deployment"] for c in self.copies[address] if c["port"] == port)
            if server in self.loading:
                return f'tgs_gpu_state{{model_name="{name}",state="loading"}} 1\n'
            label = f'{{model_name="{self.answers_as or name}"}}'
            waiting = min(self.in_progress, 1)
            running = self.in_progress - waiting
            return f"vllm:num_requests_running{label} {running}.0\nvllm:num_requests_waiting{label} {waiting}.0\n"
        return json.dumps(self._traefik(address))

    def _traefik(self, address):
        """What Traefik's API shows of the files in its folder."""
        state = {"routers": {}, "services": {"api@internal": {}}, "middlewares": {}}
        for file in self.route_files(address):
            for kind, entries in file["http"].items():
                state[kind] |= {f"{name}@file": entry for name, entry in entries.items()}
        for service in state["services"].values():
            servers = [server["url"] for server in service.get("loadBalancer", {}).get("servers", [])]
            service["serverStatus"] = {url: "UP" if url in self.up else "DOWN" for url in servers}
        return state

    def route_files(self, address):
        """Those of `tgs files`, and those of tgs-machine, which fills in the servers and the limit."""
        files = [yaml.safe_load(text) for name, text in self.files[address].items() if name.startswith("routes/")]
        for name, (urls, limit) in self.routes[address].items():
            file = json.loads(json.dumps(self.settings[address]["routes"][name]))
            file["http"]["services"][f"{name}-copies"]["loadBalancer"]["servers"] = [{"url": url} for url in urls]
            file["http"]["middlewares"][f"{name}-limit"]["inFlightReq"]["amount"] = limit
            files.append(file)
        return files
