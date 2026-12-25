#!/bin/sh
# Runs once before everything else: SSH keys, and the files of every machine.
set -e
cd /setup
if [ ! -e id_ed25519 ]; then
    ssh-keygen -q -t ed25519 -N '' -C tgs-scaler -f id_ed25519
    for machine in gpu-a gpu-b gpu-c gpu-d router-1 router-2; do
        ssh-keygen -q -t ed25519 -N '' -C "$machine" -f "host_key_$machine"
        echo "$machine $(cut -d' ' -f1,2 "host_key_$machine.pub")" >> known_hosts
    done
    echo "restrict,command=\"sudo /usr/local/sbin/tgs-machine\" $(cat id_ed25519.pub)" > authorized_keys
fi
install -m 0600 id_ed25519 known_hosts /ssh/
sed 's/10.0.0.10\/24/10.77.0.100\/24/' /repo/router/keepalived.example.conf > keepalived.conf

mkdir -p /state/settings && cp -n /simulation/settings/*.yaml /state/settings/
tgs --settings /state/settings files --out /state/files
