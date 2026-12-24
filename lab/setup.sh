#!/bin/sh
# Runs once before everything else: SSH keys, the machines' files and the files of the sleep group.
set -e
cd /setup
if [ ! -e id_ed25519 ]; then
    ssh-keygen -q -t ed25519 -N '' -C tgs-scaler -f id_ed25519
    for machine in gpu-a gpu-b router-1 router-2; do
        ssh-keygen -q -t ed25519 -N '' -C "$machine" -f "host_key_$machine"
        echo "$machine $(cut -d' ' -f1,2 "host_key_$machine.pub")" >> known_hosts
    done
    echo "restrict,command=\"sudo /usr/local/sbin/tgs-machine\" $(cat id_ed25519.pub)" > authorized_keys
fi
install -d /root/.ssh /ssh && install -m 0600 id_ed25519 known_hosts /ssh/

cp /lab/machine-gpu.json /lab/machine-router.json .
sed 's/10.0.0.10\/24/10.77.0.100\/24/' /repo/router/keepalived.example.conf > keepalived.conf

mkdir -p /state && cp -rn /lab/config /lab/models /state/
tgs --config /state/config sleep-group small-models --out /groups
cp /groups/small-models/router/*.yaml /routes-1/
cp /groups/small-models/router/*.yaml /routes-2/
