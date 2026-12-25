# A GPU machine or a router machine, as a container: SSH, sudo and tgs-machine as docs/install.md sets them up. A GPU
# machine also has its own Docker, a stand-in for nvidia-smi, and the image that `tgs` starts (`tgs-gpu`, in compose.yaml).
FROM docker:29.10.2-dind
RUN apk add --no-cache curl keepalived openssh-server python3 rsync sudo
RUN adduser -D -s /bin/sh tgs && echo 'tgs:*' | chpasswd -e && install -d -o tgs -g tgs -m 0700 /home/tgs/.ssh
COPY controller/tgs-machine /usr/local/sbin/
RUN echo 'tgs ALL=(root) NOPASSWD: /usr/local/sbin/tgs-machine' > /etc/sudoers.d/tgs-machine \
    && echo 'Defaults!/usr/local/sbin/tgs-machine env_keep += "SSH_ORIGINAL_COMMAND"' >> /etc/sudoers.d/tgs-machine \
    && chmod 0440 /etc/sudoers.d/tgs-machine && visudo -cf /etc/sudoers.d/tgs-machine
COPY simulation/machine/copy-files simulation/machine/nvidia-smi simulation/machine/start.sh /usr/local/bin/
COPY simulation/machine/gpu_exporter.py /
COPY --from=tgs-gpu / /images/tgs-gpu/
ENTRYPOINT ["start.sh"]
