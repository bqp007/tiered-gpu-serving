#!/bin/sh
# First process of a simulated machine. ROLE is gpu or router.
set -e
folder=/etc/tiered-gpu-serving
install -o tgs -g tgs -m 0600 /setup/authorized_keys /home/tgs/.ssh/authorized_keys
install -m 0600 "/setup/host_key_$(hostname)" /etc/ssh/ssh_host_ed25519_key

copy-files

if [ "$ROLE" = gpu ]; then
    cat > "$folder/.env" <<END
FAKE_VLLM_DIR=/root/.cache/huggingface
FAKE_START_S=$FAKE_START_S
FAKE_HOLD_S=$FAKE_HOLD_S
FAKE_SLEEP_S=0.4
END
    rm -f /var/run/docker.pid
    dockerd --log-level error --add-runtime nvidia=runc & # the compose files ask for the runtime of NVIDIA
    until docker info >/dev/null 2>&1; do sleep 0.5; done
    if ! docker image inspect tgs-gpu:v1 >/dev/null 2>&1; then
        tar -C /images/tgs-gpu -c . | docker import --change 'ENTRYPOINT ["tgs-gpu"]' \
            --change 'ENV PATH=/usr/local/bin:/usr/bin:/bin VLLM_SERVER_DEV_MODE=1' - tgs-gpu:v1
    fi
    for file in "$folder"/sleep-groups/*/compose.yaml; do
        if [ -e "$file" ]; then docker compose -f "$file" up -d; fi
    done
    python3 /gpu_exporter.py &
else
    until curl -sf http://127.0.0.1:8080/ping >/dev/null; do sleep 0.5; done # Traefik shares this network
    install -D -m 0644 /setup/keepalived.conf /etc/keepalived/keepalived.conf
    keepalived --dont-fork --log-console &
fi
echo "$(hostname): ready"
exec /usr/sbin/sshd -D -e
