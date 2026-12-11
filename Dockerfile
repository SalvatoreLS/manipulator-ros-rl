FROM ros:humble-ros-base

RUN apt-get update && apt-get install -y --no-install-recommends \
        procps \
        python3-pip \
        ros-humble-control-msgs \
        ros-humble-controller-manager \
        ros-humble-gz-ros2-control \
        ros-humble-joint-state-broadcaster \
        ros-humble-position-controllers \
        ros-humble-robot-state-publisher \
        ros-humble-ros-gz-bridge \
        ros-humble-ros-gz-sim \
        ros-humble-ros2controlcli \
        ros-humble-tf2-ros \
        ros-humble-xacro \
    && rm -rf /var/lib/apt/lists/*

# CPU by default. For GPU: --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128
# Newer stable-baselines3 releases replace the pinned torch with a multi-GB CUDA build.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip3 install --no-cache-dir torch==2.7.0 --index-url "$TORCH_INDEX" \
    && pip3 freeze | grep '^torch==' > /tmp/constraints.txt \
    && pip3 install --no-cache-dir -c /tmp/constraints.txt --extra-index-url "$TORCH_INDEX" \
        "packaging>=24.0" \
        gymnasium \
        keyboard \
        pynput \
        stable-baselines3==2.8.0 \
        tensorboard \
        tqdm

# Builds only the packages the simulation needs.
COPY colcon-defaults.yaml /etc/colcon-defaults.yaml
ENV COLCON_DEFAULTS_FILE=/etc/colcon-defaults.yaml

WORKDIR /ros2_rl_ws

COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
