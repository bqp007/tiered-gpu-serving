"""Pretend machines, copies and Traefik: what tgs-machine and HTTP answer in the fleet of the example settings."""

import json
from datetime import UTC, datetime, timedelta

from tgs.files import copy_compose_file, helper_settings, version
from tgs.fleet import MachineError
from tgs.settings import managed


class World:
    def __init__(self, company, deployments, now=None):
        self.company, self.deployments, self.now = company, deployments, now or datetime.now(UTC)
        self.settings = helper_settings(company, deployments)
        self.versions = {  # of the compose files, the same on all machines
            name: "a-teams-own" if d.compose_file else version(copy_compose_file(company, d))
            for name, d in managed(deployments).items()
        }
        self.copies = {address: [] for address, given in self.settings.items() if "devices" in given}
        self.routes = {address: {} for address, given in self.settings.items() if "routes" in given}
        self.silent = set()  # addresses, URLs or machine names that do not answer
        self.up = {f"http://gpu-{m}:{port}" for m, port in (("c.internal", 9030), ("d.internal", 9000))}  # for Traefik
        self.busy = {}  # by address: devices in use by something else
        self.requests = []
        self.in_progress = 3  # requests in each copy
        self.answers_as = None  # another model on the ports of all copies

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
            return json.loads(json.dumps(self.settings[address])) | {"versions": self.versions}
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
        if address in self.silent or url.rsplit("/", 1)[0] in self.silent:
            return None
        if url.endswith("/health"):
            return ""
        if url.endswith("/metrics"):
            port = int(url.split("/")[2].split(":")[1])
            name = next(c["deployment"] for c in self.copies[address] if c["port"] == port)
            label = f'{{model_name="{self.answers_as or name}"}}'
            waiting = min(self.in_progress, 1)
            running = self.in_progress - waiting
            return f"vllm:num_requests_running{label} {running}.0\nvllm:num_requests_waiting{label} {waiting}.0\n"
        return json.dumps(self._traefik(address))

    def _traefik(self, address):
        services, middlewares = {"api@internal": {}}, {}

        def balancer(urls):
            status = {url: "UP" if url in self.up else "DOWN" for url in urls}
            return {"loadBalancer": {"servers": [{"url": url} for url in urls]}, "serverStatus": status}

        for name, d in self.deployments.items():
            for number, group in enumerate(d.sleep_groups, 1):
                machine = self.company.machines[self.company.sleep_groups[group].machine].address
                url = f"http://{machine}:{self.company.port(str(self.company.sleep_groups[group].gpu))}"
                services[f"{name}-{number}@file"] = balancer([url])
        for name, (urls, limit) in self.routes[address].items():
            if name in self.deployments and self.deployments[name].sleep_groups:
                services[f"{name}-first@file"] = {}  # the failover from these copies to the sleeping ones
            services[f"{name}-copies@file"] = balancer(urls)
            middlewares[f"{name}-limit@file"] = {"inFlightReq": {"amount": limit}}
        return {"services": services, "middlewares": middlewares}
