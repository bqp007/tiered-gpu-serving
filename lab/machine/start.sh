#!/bin/sh
# First process of a lab machine. ROLE is gpu or router.
set -e
install -o tgs -g tgs -m 0600 /setup/authorized_keys /home/tgs/.ssh/authorized_keys
install -m 0600 "/setup/host_key_$(hostname)" /etc/ssh/ssh_host_ed25519_key
install -d /etc/tiered-gpu-serving
install -m 0600 "/setup/machine-$ROLE.json" /etc/tiered-gpu-serving/machine.json

if [ "$ROLE" = gpu ]; then
    rm -f /var/run/docker.pid
    dockerd --log-level error &
    until docker info >/dev/null 2>&1; do sleep 0.5; done
    if ! docker image inspect lab-vllm >/dev/null 2>&1; then
        tar -C /images/vllm -c . | docker import --change 'ENTRYPOINT ["vllm"]' --change 'ENV PATH=/usr/local/bin:/usr/bin:/bin' - lab-vllm
    fi
    python3 /gpu_exporter.py &
else
    until curl -sf http://127.0.0.1:8080/ping >/dev/null; do sleep 0.5; done # Traefik shares this network
    install -D -m 0644 /setup/keepalived.conf /etc/keepalived/keepalived.conf
    keepalived --dont-fork --log-console &
fi
echo "$(hostname): ready"
exec /usr/sbin/sshd -D -e
