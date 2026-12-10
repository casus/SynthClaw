# Hardened Blender + SynthClaw rendering worker for the OE Benchmark.
# LLM API calls remain strictly on the host controller; this container runs with --network none.
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    BLENDER_VERSION=5.0.1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    xz-utils \
    python3 \
    python3-pip \
    libx11-6 \
    libxi6 \
    libxrender1 \
    libxxf86vm1 \
    libxfixes3 \
    libgl1 \
    libegl1 \
    libsm6 \
    libxkbcommon0 \
    && rm -rf /var/lib/apt/lists/*

# Install pinned Blender headless binary (x86_64 Linux)
RUN curl -fsSL "https://download.blender.org/release/Blender5.0/blender-${BLENDER_VERSION}-linux-x64.tar.xz" -o /tmp/blender.tar.xz \
    && mkdir -p /opt/blender \
    && tar -xf /tmp/blender.tar.xz -C /opt/blender --strip-components=1 \
    && rm -f /tmp/blender.tar.xz \
    && ln -s /opt/blender/blender /usr/local/bin/blender

# Non-root execution user
RUN useradd -m -u 1000 worker

WORKDIR /workspace

# Copy SynthClaw core and OE benchmark package (build context = repository root)
COPY pyproject.toml README.md LICENSE SKILL.md /workspace/
COPY src/ /workspace/src/
COPY scripts/ /workspace/scripts/
COPY experiments/benchmarks/oe_benchmark/pyproject.toml /workspace/experiments/benchmarks/oe_benchmark/
COPY experiments/benchmarks/oe_benchmark/README.md /workspace/experiments/benchmarks/oe_benchmark/
COPY experiments/benchmarks/oe_benchmark/configs/ /workspace/experiments/benchmarks/oe_benchmark/configs/
COPY experiments/benchmarks/oe_benchmark/src/ /workspace/experiments/benchmarks/oe_benchmark/src/
COPY experiments/benchmarks/oe_benchmark/scripts/ /workspace/experiments/benchmarks/oe_benchmark/scripts/

RUN pip3 install --no-cache-dir -e /workspace \
    && pip3 install --no-cache-dir -e /workspace/experiments/benchmarks/oe_benchmark

USER 1000:1000
WORKDIR /workspace/experiments/benchmarks/oe_benchmark

ENTRYPOINT ["python3", "scripts/run_optimization.py"]
CMD ["--config", "configs/experiment.yaml", "--agent", "random"]
