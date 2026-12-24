# A GPU machine or a router machine, as a container: SSH, sudo and tgs-machine as machine-helper/README.md sets them
# up. A GPU machine also has its own Docker, a stand-in for nvidia-smi and an image with the stand-in for vLLM.
FROM python:3.13-slim AS vllm
COPY lab/vllm /usr/local/bin/vllm

FROM docker:dind
RUN apk add --no-cache curl keepalived openssh-server python3 sudo
RUN adduser -D -s /bin/sh tgs && echo 'tgs:*' | chpasswd -e && install -d -o tgs -g tgs -m 0700 /home/tgs/.ssh
COPY machine-helper/tgs-machine /usr/local/sbin/
RUN echo 'tgs ALL=(root) NOPASSWD: /usr/local/sbin/tgs-machine' > /etc/sudoers.d/tgs-machine \
    && echo 'Defaults!/usr/local/sbin/tgs-machine env_keep += "SSH_ORIGINAL_COMMAND"' >> /etc/sudoers.d/tgs-machine \
    && chmod 0440 /etc/sudoers.d/tgs-machine && visudo -cf /etc/sudoers.d/tgs-machine
COPY lab/machine/nvidia-smi lab/machine/start.sh /usr/local/bin/
COPY lab/machine/gpu_exporter.py /
COPY --from=vllm / /images/vllm/
ENTRYPOINT ["start.sh"]
